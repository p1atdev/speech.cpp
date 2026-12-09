#include "latent-encoder.h"

#include <algorithm>
#include <string>

#include "error.h"
#include "layers.h"

namespace irodori {

/*
 * Each head's query and key get their own RMSNorm, then RoPE that rotates neighbouring pairs of channels
 * (GGML_ROPE_TYPE_NORMAL, the complex multiplication of the official model) across the whole head, at the patch's index.
 */

LatentEncoder::LatentEncoder(const ModelFile & m, const std::string & name) : m_(m), name_(name) {
    const std::string p = "irodori-tts." + name + ".";
    dim_ = (int) m.u32(p + "dim");
    heads_ = (int) m.u32(p + "num_heads");
    layers_ = (int) m.u32(p + "num_layers");
    patch_ = (int) m.u32(p + "patch_size");
    latent_dim_ = (int) m.u32("irodori-tts.latent_dim");
    pad_ = m.boolean("irodori-tts.pad_last_patch");
    eps_ = m.f32("irodori-tts.norm_eps");
    theta_ = m.f32("irodori-tts.rope_theta");
}

int64_t LatentEncoder::patches(int64_t frames) const { return pad_ ? (frames + patch_ - 1) / patch_ : frames / patch_; }

ggml_tensor * LatentEncoder::build(Graph & g, const std::vector<float> & latent, ggml_tensor ** encoded) const {
    ggml_context * ctx = g.ctx();
    const Layers l{ctx, m_, eps_};
    const int64_t frames = (int64_t) latent.size() / latent_dim_, patches = this->patches(frames);
    if (patches == 0) {
        throw Error(Fault::OutOfRange, name_ == "speaker" ? "the reference is shorter than one patch of the speaker encoder"
                                                          : "the audio a continuation follows is shorter than one patch of its encoder");
    }
    const int head_dim = dim_ / heads_;
    // A patch is its frames one after another, which the row-major latent already is; the last is padded with zeros.
    std::vector<float> whole((size_t) patches * patch_ * latent_dim_, 0.0f);
    std::copy(latent.begin(), latent.begin() + std::min<int64_t>(frames, patches * patch_) * latent_dim_, whole.begin());
    const std::string p = name_ + ".";
    ggml_tensor * x = l.linear(g.input(whole, (int64_t) patch_ * latent_dim_, patches), p + "in_proj");
    x = ggml_scale(ctx, x, 1.0f / 6.0f);

    std::vector<int32_t> positions(patches);
    for (int64_t i = 0; i < patches; i++) positions[i] = (int32_t) i;
    ggml_tensor * pos = g.input(positions, patches);
    for (int i = 0; i < layers_; i++) {
        const std::string b = p + "blk." + std::to_string(i) + ".";
        ggml_tensor * h = l.rms(x, b + "attn_norm");
        auto heads = [&](const char * w) {
            return ggml_reshape_4d(ctx, mul_mat(ctx, m_.tensor(b + w), h), head_dim, heads_, patches, 1);
        };
        ggml_tensor * q = ggml_mul(ctx, ggml_rms_norm(ctx, heads("attn_q"), eps_), m_.tensor(b + "q_norm"));
        ggml_tensor * k = ggml_mul(ctx, ggml_rms_norm(ctx, heads("attn_k"), eps_), m_.tensor(b + "k_norm"));
        q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * y = ggml_reshape_2d(ctx, l.attention(q, k, heads("attn_v"), nullptr), dim_, patches);
        y = ggml_mul(ctx, y, ggml_sigmoid(ctx, mul_mat(ctx, m_.tensor(b + "attn_gate"), h)));
        x = ggml_add(ctx, x, mul_mat(ctx, m_.tensor(b + "attn_o"), y));
        x = ggml_add(ctx, x, l.swiglu(l.rms(x, b + "ffn_norm"), b));
    }
    if (encoded) *encoded = x;
    return l.rms(x, p + "norm");
}

ggml_tensor * LatentEncoder::with_summary(Graph & g, ggml_tensor * states) {
    ggml_context * ctx = g.ctx();
    ggml_tensor * mean = ggml_reshape_2d(ctx, ggml_mean(ctx, ggml_cont(ctx, ggml_transpose(ctx, states))), states->ne[0], 1);
    return ggml_concat(ctx, mean, states, 1);
}

}  // namespace irodori
