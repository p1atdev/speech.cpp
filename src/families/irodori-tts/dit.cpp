#include "dit.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace irodori {

/*
 * The latent attends to itself, then to the text, the speaker, the caption, the style and the preceding audio, in one
 * softmax over the concatenated keys. Each head's query and key get their own RMSNorm; RoPE (neighbouring pairs, as the
 * official complex multiplication) turns only the first half of the heads, since the official model splits the head
 * axis rather than the channels: of the latent's own queries and keys, at the target's frames, and of the preceding
 * audio's keys, at each patch's first frame. The other conditions' keys and values carry no position.
 */

Dit::Dit(const ModelFile & m, ggml_backend_t backend, std::optional<Attention> attention) : m_(m) {
    meanflow_ = m.one_of("irodori-tts.flow", {"meanflow", "rf_velocity"}) == "meanflow";
    dim_ = (int) m.u32("irodori-tts.dit.dim");
    heads_ = (int) m.u32("irodori-tts.dit.num_heads");
    layers_ = (int) m.u32("irodori-tts.dit.num_layers");
    timestep_dim_ = (int) m.u32("irodori-tts.dit.timestep_dim");
    latent_dim_ = (int) m.u32("irodori-tts.latent_dim");
    eps_ = m.f32("irodori-tts.norm_eps");
    theta_ = m.f32("irodori-tts.rope_theta");
    attention_ = choose_attention(backend, dim_ / heads_, attention, "the DiT");
}

std::vector<float> timestep_embedding(float t, int dim) {
    const int half = dim / 2;
    const float log_base = std::log(10000.0f);
    std::vector<float> out(dim);
    for (int i = 0; i < half; i++) {
        const float frequency = 1000.0f * std::exp(-log_base * (float) i / (float) half);
        const float arg = t * frequency;
        out[i] = std::cos(arg);
        out[half + i] = std::sin(arg);
    }
    return out;
}

ggml_tensor * Dit::build(Graph & g, const std::vector<float> & x_in, int frames, float t, float delta, const Conditions & c,
                         const std::vector<Branch> & branch_list, const SpeakerScale & scale, std::vector<ggml_tensor *> * blocks,
                         ggml_tensor ** cond_out) const {
    ggml_context * ctx = g.ctx();
    const Layers l{ctx, m_, eps_, attention_};
    const int head_dim = dim_ / heads_, half = heads_ / 2;
    const int64_t s = frames, branches = (int64_t) branch_list.size();
    // The keys after the latent's own, in this order.
    const int64_t text_from = s, untagged_from = text_from + c.text_tokens, speaker_from = untagged_from + c.untagged_tokens;
    const int64_t caption_from = speaker_from + c.speaker_tokens, style_from = caption_from + c.caption_tokens;
    const int64_t prefix_from = style_from + c.style_tokens, n_kv = prefix_from + c.prefix_tokens;
    bool noise = false, masked = c.untagged_tokens > 0;
    for (const Branch & b : branch_list) {
        noise = noise || b.speaker == Branch::Speaker::Noise;
        masked = masked || !b.text || b.speaker == Branch::Speaker::Left || !b.caption || !b.style;
    }

    auto mlp3 = [&](const std::string & prefix, ggml_tensor * x) {
        x = ggml_silu(ctx, mul_mat(ctx, m_.tensor(prefix + ".0"), x));
        x = ggml_silu(ctx, mul_mat(ctx, m_.tensor(prefix + ".1"), x));
        return mul_mat(ctx, m_.tensor(prefix + ".2"), x);
    };
    ggml_tensor * cond = mlp3("dit.cond", g.input(timestep_embedding(t, timestep_dim_), timestep_dim_));
    if (meanflow_) cond = ggml_add(ctx, cond, mlp3("dit.delta_cond", g.input(timestep_embedding(delta, timestep_dim_), timestep_dim_)));
    if (cond_out) *cond_out = cond;
    auto chunk = [&](int k) { return ggml_view_1d(ctx, cond, dim_, (size_t) k * dim_ * ggml_element_size(cond)); };

    // Every branch starts from the same latent; they part where their conditions differ.
    std::vector<float> x_rep;
    for (int b = 0; b < branches; b++) x_rep.insert(x_rep.end(), x_in.begin(), x_in.end());
    ggml_tensor * x = l.linear(g.input(x_rep, latent_dim_, s, branches), "dit.in_proj");

    auto section = [&](const std::vector<float> & values, int tokens) {
        return tokens > 0 ? g.input(values, values.size() / tokens, tokens) : nullptr;
    };
    ggml_tensor * text = section(c.text, c.text_tokens), * untagged = section(c.untagged, c.untagged_tokens);
    ggml_tensor * speaker = section(c.speaker, c.speaker_tokens), * caption = section(c.caption, c.caption_tokens);
    ggml_tensor * speaker_noise = noise ? section(c.speaker_noise, c.speaker_tokens) : nullptr;
    ggml_tensor * style = section(c.style, c.style_tokens), * prefix = section(c.prefix, c.prefix_tokens);
    auto positions = [&](int64_t n, int first, int step) {
        std::vector<int32_t> p(n);
        for (int64_t i = 0; i < n; i++) p[i] = (int32_t) (first + i * step);
        return g.input(p, n);
    };
    ggml_tensor * pos = positions(s, c.target_start, 1);
    ggml_tensor * prefix_pos = prefix ? positions(c.prefix_tokens, 0, c.prefix_patch) : nullptr;
    // A branch leaves a condition out by masking its keys; noise in the speaker's place is attended to whole. The text
    // and the text without its tags are both in the keys where the request has tags, and each branch masks one of them.
    ggml_tensor * mask = nullptr;
    if (masked) {
        std::vector<float> m((size_t) n_kv * s * branches, 0.0f);
        for (int64_t b = 0; b < branches; b++) {
            auto leave_out = [&](int64_t from, int64_t to) {
                for (int64_t q = 0; q < s; q++)
                    for (int64_t k = from; k < to; k++) m[((size_t) b * s + q) * n_kv + k] = -INFINITY;
            };
            const Branch & br = branch_list[b];
            if (!br.text || !br.tags) leave_out(text_from, untagged_from);
            if (!br.text || br.tags) leave_out(untagged_from, speaker_from);
            if (br.speaker == Branch::Speaker::Left) leave_out(speaker_from, caption_from);
            if (!br.caption) leave_out(caption_from, style_from);
            if (!br.style) leave_out(style_from, prefix_from);
        }
        mask = g.half_input(m, n_kv, s, 1, branches);
    }

    // Both AdaLN layers of a block split the same condition into shift, scale and gate, each through its own weights.
    auto adaln = [&](ggml_tensor * x, const std::string & prefix, ggml_tensor ** gate) {
        auto part = [&](const char * name, int k) {
            ggml_tensor * base = chunk(k);
            const std::string p = prefix + "." + name;
            ggml_tensor * low = mul_mat(ctx, m_.tensor(p + ".down"), ggml_silu(ctx, base));
            return ggml_add(ctx, l.linear(low, p + ".up"), base);
        };
        ggml_tensor * shift = part("shift", 0), * scale = part("scale", 1);
        *gate = ggml_tanh(ctx, part("gate", 2));
        return l.modulate(ggml_rms_norm(ctx, x, eps_), shift, scale);
    };
    auto rope_half = [&](ggml_tensor * t4, ggml_tensor * at) {
        const int64_t n = t4->ne[2], batch = t4->ne[3];
        ggml_tensor * turned = ggml_cont(ctx, ggml_view_4d(ctx, t4, head_dim, half, n, batch, t4->nb[1], t4->nb[2], t4->nb[3], 0));
        ggml_tensor * kept = ggml_view_4d(ctx, t4, head_dim, heads_ - half, n, batch, t4->nb[1], t4->nb[2], t4->nb[3], (size_t) half * t4->nb[1]);
        turned = ggml_rope_ext(ctx, turned, at, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_concat(ctx, turned, ggml_cont(ctx, kept), 1);
    };

    for (int i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        ggml_tensor * gate = nullptr;
        ggml_tensor * h = adaln(x, b + "attn_ada", &gate);
        auto heads = [&](const std::string & w, ggml_tensor * in, int64_t n, int64_t batch) {
            return ggml_reshape_4d(ctx, mul_mat(ctx, m_.tensor(b + w), in), head_dim, heads_, n, batch);
        };
        auto norm = [&](ggml_tensor * t4, const char * w) { return ggml_mul(ctx, ggml_rms_norm(ctx, t4, eps_), m_.tensor(b + w)); };
        ggml_tensor * q = rope_half(norm(heads("attn_q", h, s, branches), "q_norm"), pos);
        ggml_tensor * k = rope_half(norm(heads("attn_k", h, s, branches), "k_norm"), pos);
        ggml_tensor * v = heads("attn_v", h, s, branches);
        auto repeat = [&](ggml_tensor * t4) {
            return branches == 1 ? t4 : ggml_repeat(ctx, t4, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t4->ne[0], t4->ne[1], t4->ne[2], branches));
        };
        // A condition's keys, normed and, for the preceding audio, turned to their frames, and its values, which every
        // branch shares.
        auto attend = [&](ggml_tensor * in, int64_t n, const std::string & name, ggml_tensor * at = nullptr) {
            ggml_tensor * ck = norm(heads("attn_k_" + name, in, n, 1), "k_norm");
            if (at) ck = rope_half(ck, at);
            k = ggml_concat(ctx, k, repeat(ck), 2);
            v = ggml_concat(ctx, v, repeat(heads("attn_v_" + name, in, n, 1)), 2);
        };
        attend(text, c.text_tokens, "text");
        if (untagged) attend(untagged, c.untagged_tokens, "text");
        if (speaker) {
            // Each branch attends to the speaker's keys and values or to those of the noise in its place, scaled where
            // the request's scale reaches it; a batch whose branches all attend to the same ones repeats them.
            const bool scaling = i < scale.layers && scale.factor != 1;
            auto per_branch = [&](ggml_tensor * kept, ggml_tensor * noised) {
                ggml_tensor * variant[2][2] = {{kept, nullptr}, {noised, nullptr}};
                std::vector<ggml_tensor *> parts;
                for (const Branch & br : branch_list) {
                    const int n = br.speaker == Branch::Speaker::Noise, scaled = scaling && br.scaled;
                    if (!variant[n][scaled]) variant[n][scaled] = ggml_scale(ctx, variant[n][0], scale.factor);
                    parts.push_back(variant[n][scaled]);
                }
                if (std::all_of(parts.begin(), parts.end(), [&](ggml_tensor * p) { return p == parts[0]; })) return repeat(parts[0]);
                ggml_tensor * out = parts[0];
                for (size_t b = 1; b < parts.size(); b++) out = ggml_concat(ctx, out, parts[b], 3);
                return out;
            };
            k = ggml_concat(ctx, k,
                            per_branch(norm(heads("attn_k_speaker", speaker, c.speaker_tokens, 1), "k_norm"),
                                       noise ? norm(heads("attn_k_speaker", speaker_noise, c.speaker_tokens, 1), "k_norm") : nullptr),
                            2);
            v = ggml_concat(ctx, v,
                            per_branch(heads("attn_v_speaker", speaker, c.speaker_tokens, 1),
                                       noise ? heads("attn_v_speaker", speaker_noise, c.speaker_tokens, 1) : nullptr),
                            2);
        }
        if (caption) attend(caption, c.caption_tokens, "caption");
        if (style) attend(style, c.style_tokens, "style");
        if (prefix) attend(prefix, c.prefix_tokens, "prefix", prefix_pos);
        ggml_tensor * y = l.attention(q, k, v, mask);
        y = ggml_mul(ctx, y, ggml_sigmoid(ctx, mul_mat(ctx, m_.tensor(b + "attn_gate"), h)));
        x = ggml_add(ctx, x, ggml_mul(ctx, mul_mat(ctx, m_.tensor(b + "attn_o"), y), gate));

        h = adaln(x, b + "ffn_ada", &gate);
        x = ggml_add(ctx, x, ggml_mul(ctx, l.swiglu(h, b), gate));
        if (blocks) blocks->push_back(x);
    }
    return l.linear(l.rms(x, "dit.out_norm"), "dit.out_proj");
}

}  // namespace irodori
