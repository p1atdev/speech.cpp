#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "error.h"

namespace cohere_transcribe {

/*
 * Activations are [channels, rows] (ne0 = channels). A head's channels are contiguous, the heads one after another.
 */

namespace {

/**
 * Whether `backend` computes flash attention of one float32 query row over float32 keys and values with a
 * half-precision mask, as the decoder's attentions ask it.
 */
bool computes_flash_attention(ggml_backend_t backend, int64_t head_dim, int64_t heads, int64_t kv_heads, int64_t positions) {
    ggml_init_params params = {ggml_tensor_overhead() * 8, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    ggml_tensor * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, 1, heads);
    ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, positions, kv_heads);
    ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, positions, kv_heads);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, positions, 1);
    ggml_tensor * attention = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(attention, GGML_PREC_F32);
    return ggml_backend_supports_op(backend, attention);
}

/** The positions of `rows` rows after `past` ones. */
std::vector<int32_t> positions_after(int64_t past, int64_t rows) {
    std::vector<int32_t> positions((size_t) rows);
    for (int64_t i = 0; i < rows; i++) positions[(size_t) i] = (int32_t) (past + i);
    return positions;
}

/** The mask of `rows` rows after `past` positions over a cache of `capacity`, [capacity, rows]: a row sees itself and the positions before it. */
std::vector<float> causal_mask(int64_t past, int64_t rows, int64_t capacity) {
    std::vector<float> mask((size_t) (capacity * rows), -INFINITY);
    for (int64_t i = 0; i < rows; i++) std::fill_n(mask.begin() + i * capacity, past + i + 1, 0.0f);
    return mask;
}

}  // namespace

/**
 * The tensors that live for one chunk's decoding: each layer's cache of the self-attention's keys and values, a row per
 * position, and the cross-attention's keys [head_dim, frames, heads] and values, [head_dim, frames, heads] for flash
 * attention and [frames, head_dim, heads], the second product's operand, for the products.
 */
struct Decoder::Session {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    std::vector<ggml_tensor *> k, v, cross_k, cross_v;
};

/** A graph of the decoder over a number of rows, with its inputs and the logits of its last row. */
struct Decoder::Pass {
    Graph g;
    ggml_tensor * tokens = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * logits = nullptr;
};

Decoder::Decoder(const ModelFile & m, ggml_backend_t backend)
    : m_(m), backend_(backend),
      hidden_((int) m.u32("cohere-transcribe.decoder.hidden_size")),
      layers_((int) m.u32("cohere-transcribe.decoder.num_layers")),
      heads_((int) m.u32("cohere-transcribe.decoder.num_heads")),
      kv_heads_((int) m.u32("cohere-transcribe.decoder.num_kv_heads")),
      head_dim_((int) m.u32("cohere-transcribe.decoder.head_dim")),
      vocab_((int) m.u32("cohere-transcribe.decoder.vocab_size")),
      max_length_((int64_t) m.u32("cohere-transcribe.generation.max_length")),
      eos_(m.i32("cohere-transcribe.generation.eos_id")),
      eps_(m.f32("cohere-transcribe.decoder.norm_eps")),
      rope_theta_(m.f32("cohere-transcribe.decoder.rope_theta")),
      flash_(computes_flash_attention(backend, head_dim_, heads_, kv_heads_, max_length_)) {}

Decoder::~Decoder() = default;

ggml_tensor * Decoder::rms_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps_), m_.tensor(name));
}

ggml_tensor * Decoder::attend(ggml_context * ctx, ggml_tensor * q, ggml_tensor * keys, ggml_tensor * values, ggml_tensor * mask) const {
    const int64_t rows = q->ne[2];
    const float scale = 1.0f / std::sqrt((float) head_dim_);
    ggml_tensor * qh = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * o;
    if (flash_) {
        o = ggml_flash_attn_ext(ctx, qh, keys, values, mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(o, GGML_PREC_F32);
    } else {
        o = ggml_cont(ctx, ggml_permute(ctx, mul_mat(ctx, values, ggml_soft_max_ext(ctx, mul_mat(ctx, keys, qh), mask, scale, 0.0f)), 0, 2, 1, 3));
    }
    return ggml_reshape_2d(ctx, o, hidden_, rows);
}

void Decoder::build(Pass & pass, const Session & s, int64_t rows) const {
    const int64_t capacity = max_length_, kv_dim = (int64_t) kv_heads_ * head_dim_;
    Graph & g = pass.g;
    ggml_context * ctx = g.ctx();
    pass.tokens = g.input(std::vector<int32_t>((size_t) rows, 0), rows);
    pass.positions = g.input(std::vector<int32_t>((size_t) rows, 0), rows);
    const std::vector<float> hidden_all((size_t) (capacity * rows), -INFINITY);
    pass.mask = flash_ ? g.half_input(hidden_all, capacity, rows) : g.input(hidden_all, capacity, rows);
    ggml_tensor * x = ggml_get_rows(ctx, m_.tensor("dec.token_embd"), pass.tokens);
    for (int l = 0; l < layers_; l++) {
        const std::string p = "dec.blk." + std::to_string(l) + ".";
        // CohereAsrV2Attention: causal self-attention, a key and value head for each heads_ / kv_heads_ query heads.
        ggml_tensor * h = rms_norm(ctx, x, p + "attn_norm");
        ggml_tensor * q = mul_mat(ctx, m_.tensor(p + "attn_q"), h);
        ggml_tensor * k = mul_mat(ctx, m_.tensor(p + "attn_k"), h);
        ggml_tensor * v = mul_mat(ctx, m_.tensor(p + "attn_v"), h);
        // Products that read the same input follow one another, so that Metal runs them without waiting between them.
        g.expand(q);
        g.expand(k);
        g.expand(v);
        q = rms_norm(ctx, ggml_reshape_3d(ctx, q, head_dim_, heads_, rows), p + "attn_q_norm");
        k = rms_norm(ctx, ggml_reshape_3d(ctx, k, head_dim_, kv_heads_, rows), p + "attn_k_norm");
        q = ggml_rope_ext(ctx, q, pass.positions, nullptr, head_dim_, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pass.positions, nullptr, head_dim_, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        g.expand(ggml_set_rows(ctx, s.k[(size_t) l], ggml_reshape_2d(ctx, k, kv_dim, rows), pass.positions));
        g.expand(ggml_set_rows(ctx, s.v[(size_t) l], v, pass.positions));
        ggml_tensor * keys = ggml_permute(ctx, ggml_reshape_3d(ctx, s.k[(size_t) l], head_dim_, kv_heads_, capacity), 0, 2, 1, 3);
        ggml_tensor * values = ggml_reshape_3d(ctx, s.v[(size_t) l], head_dim_, kv_heads_, capacity);
        values = flash_ ? ggml_permute(ctx, values, 0, 2, 1, 3) : ggml_cont(ctx, ggml_permute(ctx, values, 1, 2, 0, 3));
        x = ggml_add(ctx, x, mul_mat(ctx, m_.tensor(p + "attn_o"), attend(ctx, q, keys, values, pass.mask)));

        // CohereAsrV2CrossAttention over the chunk's frames.
        h = rms_norm(ctx, x, p + "cross_norm");
        q = rms_norm(ctx, ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "cross_q"), h), head_dim_, heads_, rows), p + "cross_q_norm");
        x = ggml_add(ctx, x, mul_mat(ctx, m_.tensor(p + "cross_o"), attend(ctx, q, s.cross_k[(size_t) l], s.cross_v[(size_t) l], nullptr)));

        h = rms_norm(ctx, x, p + "ffn_norm");
        ggml_tensor * gate = mul_mat(ctx, m_.tensor(p + "ffn_gate"), h);
        ggml_tensor * up = mul_mat(ctx, m_.tensor(p + "ffn_up"), h);
        g.expand(gate);
        g.expand(up);
        x = ggml_add(ctx, x, mul_mat_f32_activations(ctx, m_.tensor(p + "ffn_down"), ggml_swiglu_split(ctx, gate, up)));
    }
    if (rows > 1) x = ggml_view_2d(ctx, x, hidden_, 1, x->nb[1], (size_t) (rows - 1) * x->nb[1]);
    pass.logits = mul_mat(ctx, m_.tensor("dec.token_embd"), rms_norm(ctx, x, "dec.norm"));
    g.output(pass.logits);
}

Generation Decoder::generate(const std::vector<float> & bridged, int64_t frames, const std::vector<int32_t> & prompt,
                             const std::function<bool(size_t)> & progress, const std::vector<int32_t> * forced,
                             std::vector<float> * logits) {
    const int64_t capacity = max_length_, kv_dim = (int64_t) kv_heads_ * head_dim_;
    Session s;
    s.context.reset(ggml_init({ggml_tensor_overhead() * (size_t) (4 * layers_), nullptr, true}));
    if (!s.context) throw Error(Fault::OutOfMemory, "cannot create the context of the decoder's caches");
    for (int l = 0; l < layers_; l++) {
        s.k.push_back(ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F32, kv_dim, capacity));
        s.v.push_back(ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F32, kv_dim, capacity));
        s.cross_k.push_back(ggml_new_tensor_3d(s.context.get(), GGML_TYPE_F32, head_dim_, frames, heads_));
        s.cross_v.push_back(flash_ ? ggml_new_tensor_3d(s.context.get(), GGML_TYPE_F32, head_dim_, frames, heads_)
                                   : ggml_new_tensor_3d(s.context.get(), GGML_TYPE_F32, frames, head_dim_, heads_));
    }
    s.buffer.reset(ggml_backend_alloc_ctx_tensors(s.context.get(), backend_));
    if (!s.buffer) throw Error(Fault::OutOfMemory, "cannot allocate the decoder's caches");
    // Flash attention reads every position of the cache, which the mask hides past the sequence; a value never written
    // there may be a NaN, which no mask hides.
    ggml_backend_buffer_clear(s.buffer.get(), 0);

    auto new_allocator = [&] {
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)),
                                                                              ggml_gallocr_free);
        if (!allocator) throw Error(Fault::OutOfMemory, "cannot create the decoder's allocator");
        return allocator;
    };

    // The cross-attention's keys and values of the chunk (CohereAsrV2CrossAttention), once.
    {
        auto allocator = new_allocator();
        Graph g;
        ggml_context * ctx = g.ctx();
        ggml_tensor * enc = g.input(bridged, hidden_, frames);
        for (int l = 0; l < layers_; l++) {
            const std::string p = "dec.blk." + std::to_string(l) + ".";
            ggml_tensor * k = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "cross_k"), enc), head_dim_, heads_, frames);
            k = rms_norm(ctx, k, p + "cross_k_norm");
            g.copy(ggml_permute(ctx, k, 0, 2, 1, 3), s.cross_k[(size_t) l]);
            ggml_tensor * v = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "cross_v"), enc), head_dim_, heads_, frames);
            g.copy(flash_ ? ggml_permute(ctx, v, 0, 2, 1, 3) : ggml_permute(ctx, v, 1, 2, 0, 3), s.cross_v[(size_t) l]);
        }
        g.compute(backend_, allocator.get());
    }

    // The prompt in one pass, which gives the logits of the first id.
    std::vector<float> step_logits;
    {
        auto allocator = new_allocator();
        Pass pass;
        const int64_t rows = (int64_t) prompt.size();
        build(pass, s, rows);
        pass.g.set(pass.tokens, prompt);
        pass.g.set(pass.positions, positions_after(0, rows));
        pass.g.set(pass.mask, causal_mask(0, rows, capacity));
        pass.g.compute(backend_, allocator.get());
        Graph::read(pass.logits, step_logits);
    }

    // Then one graph of a step, which every step computes again with its id, position and mask.
    auto allocator = new_allocator();
    Pass step;
    build(step, s, 1);
    Generation gen;
    const size_t limit = (size_t) (max_length_ - (int64_t) prompt.size());
    for (int64_t pos = (int64_t) prompt.size();; pos++) {
        const size_t written = gen.ids.size();
        int32_t next;
        if (forced) {
            if (written >= forced->size()) break;
            next = (*forced)[written];
        } else {
            next = (int32_t) (std::max_element(step_logits.begin(), step_logits.end()) - step_logits.begin());
        }
        if (logits) logits->insert(logits->end(), step_logits.begin(), step_logits.end());
        gen.ids.push_back(next);
        if (!progress(gen.ids.size())) return gen;
        if (next == eos_) break;
        if (gen.ids.size() >= limit) {
            gen.limited = true;
            break;
        }
        step.g.set(step.tokens, std::vector<int32_t>{next});
        step.g.set(step.positions, positions_after(pos, 1));
        step.g.set(step.mask, causal_mask(pos, 1, capacity));
        if (written == 0) step.g.compute(backend_, allocator.get());
        else step.g.compute_again(backend_);
        Graph::read(step.logits, step_logits);
    }
    return gen;
}

}  // namespace cohere_transcribe
