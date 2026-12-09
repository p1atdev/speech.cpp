#include "encoder.h"

#include <cmath>

namespace cohere_transcribe {

/*
 * Activations are [channels, frames] (ne0 = channels). The subsampling runs on [channels, mels, frames], channels
 * fastest as well, an image whose width is the mel axis and height the time axis.
 */

namespace {

/**
 * The depthwise convolution of `x` [channels, width, height] by `kernel` [kw, kh, 1, channels], [channels, width',
 * height']: ggml_conv_2d_dw_direct() on the channel-fastest layout, which its result keeps, with the kernel's taps
 * channel-fastest as well, as the CPU asserts and Vulkan's shader reads them without looking at the strides.
 */
ggml_tensor * depthwise(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int stride, int pad_w, int pad_h) {
    kernel = ggml_permute(ctx, ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0)), 3, 2, 0, 1);
    ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, kernel, ggml_permute(ctx, x, 2, 0, 1, 3), stride, stride, pad_w, pad_h, 1, 1);
    return ggml_permute(ctx, y, 1, 2, 0, 3);
}

}  // namespace

Encoder::Encoder(const ModelFile & m)
    : m_(m),
      mels_((int) m.u32("cohere-transcribe.frontend.n_mels")),
      d_model_((int) m.u32("cohere-transcribe.encoder.d_model")),
      layers_((int) m.u32("cohere-transcribe.encoder.num_layers")),
      heads_((int) m.u32("cohere-transcribe.encoder.num_heads")),
      conv_kernel_((int) m.u32("cohere-transcribe.encoder.conv_kernel")),
      sub_layers_(0),
      eps_(m.f32("cohere-transcribe.encoder.norm_eps")),
      rope_theta_(m.f32("cohere-transcribe.encoder.rope_theta")),
      ff_scale_(m.f32("cohere-transcribe.encoder.ff_scale")) {
    for (uint32_t f = m.u32("cohere-transcribe.encoder.subsampling_factor"); f > 1; f /= 2) sub_layers_++;
}

int64_t Encoder::subsampled_frames(int64_t frames) const {
    // A convolution of width 3 and stride 2 padded by 1 on either side.
    for (int i = 0; i < sub_layers_; i++) frames = (frames - 1) / 2 + 1;
    return frames;
}

ggml_tensor * Encoder::linear(ggml_context * ctx, ggml_tensor * x, const std::string & name, bool bias) const {
    ggml_tensor * y = mul_mat(ctx, m_.tensor(name + ".weight"), x);
    return bias ? ggml_add(ctx, y, m_.tensor(name + ".bias")) : y;
}

ggml_tensor * Encoder::rms_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps_), m_.tensor(name));
}

ggml_tensor * Encoder::subsample(Graph & g, const std::vector<float> & features, int64_t frames) const {
    ggml_context * ctx = g.ctx();
    // CohereAsrV2EncoderSubsamplingConv2D: a 3x3 convolution of stride 2, then (depthwise 3x3 of stride 2, pointwise)
    // for each further halving, each followed by a SiLU. The first convolution, of one input channel, is the product
    // of its kernel [9, channels] with the input's im2col [9, positions], channel-fastest.
    ggml_tensor * w0 = m_.tensor("sub.conv.0.weight");
    ggml_tensor * in = g.input(features, mels_, frames);
    ggml_tensor * cols = ggml_im2col(ctx, w0, in, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32);
    const int64_t c = w0->ne[3];
    ggml_tensor * x = mul_mat(ctx, ggml_reshape_2d(ctx, w0, w0->ne[0] * w0->ne[1], c), ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1] * cols->ne[2]));
    x = ggml_reshape_3d(ctx, ggml_silu(ctx, ggml_add(ctx, x, m_.tensor("sub.conv.0.bias"))), c, cols->ne[1], cols->ne[2]);
    for (int i = 1; i < sub_layers_; i++) {
        const std::string p = "sub.conv." + std::to_string(i);
        x = ggml_add(ctx, depthwise(ctx, x, m_.tensor(p + ".dw.weight"), 2, 1, 1), m_.tensor(p + ".dw.bias"));
        const int64_t w = x->ne[1], h = x->ne[2];
        x = ggml_reshape_3d(ctx, ggml_silu(ctx, linear(ctx, ggml_reshape_2d(ctx, x, c, w * h), p + ".pw", true)), c, w, h);
    }
    // The subsampler flattens (channels, mels) with the mel axis fastest.
    const int64_t w = x->ne[1], h = x->ne[2];
    x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), w * c, h);
    return linear(ctx, x, "sub.out", true);
}

ggml_tensor * Encoder::feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    ggml_tensor * h = rms_norm(ctx, x, name + "_norm.weight");
    h = ggml_mul(ctx, ggml_silu(ctx, linear(ctx, h, name + "_gate", true)), linear(ctx, h, name + "_up", true));
    // The down projection's inputs reach 25,462 in the 2B model's 46th layer on a FLEURS clip (transformers, CPU,
    // float32), within a factor of 2.6 of half precision's 65504, in which Metal and Vulkan otherwise stage them.
    h = ggml_add(ctx, mul_mat_f32_activations(ctx, m_.tensor(name + "_down.weight"), h), m_.tensor(name + "_down.bias"));
    return ggml_add(ctx, x, ggml_scale(ctx, h, ff_scale_));
}

ggml_tensor * Encoder::attention(ggml_context * ctx, ggml_tensor * x, ggml_tensor * positions, const std::string & name) const {
    const int64_t t = x->ne[1], head_dim = d_model_ / heads_;
    ggml_tensor * h = rms_norm(ctx, x, name + "_norm.weight");
    ggml_tensor * q = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(name + "_q.weight"), h), head_dim, heads_, t);
    ggml_tensor * k = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(name + "_k.weight"), h), head_dim, heads_, t);
    ggml_tensor * v = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(name + "_v.weight"), h), head_dim, heads_, t);
    q = rms_norm(ctx, q, name + "_q_norm.weight");
    k = rms_norm(ctx, k, name + "_k_norm.weight");
    // NEOX rotation pairs channel i with i + head_dim / 2, as rotate_half() does.
    q = ggml_rope_ext(ctx, q, positions, nullptr, (int) head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, positions, nullptr, (int) head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * qh = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    ggml_tensor * kh = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    ggml_tensor * weights = ggml_soft_max_ext(ctx, mul_mat(ctx, kh, qh), nullptr, 1.0f / std::sqrt((float) head_dim), 0.0f);
    ggml_tensor * o = mul_mat(ctx, vt, weights);
    o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), d_model_, t);
    return ggml_add(ctx, x, linear(ctx, o, name + "_out", true));
}

/**
 * CohereAsrV2EncoderConvolutionModule on a pre-RMSNorm residual: the pointwise convolution to twice the channels and
 * its GLU, which the converter splits into the two halves' products, the depthwise convolution with its batch norm,
 * which the converter folds into it, the SiLU and the second pointwise convolution. The depthwise convolution takes
 * [channels, T] as an image one row high with the padding of its width.
 */
ggml_tensor * Encoder::convolution(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    const int64_t t = x->ne[1];
    ggml_tensor * h = rms_norm(ctx, x, name + "_norm.weight");
    h = ggml_mul(ctx, linear(ctx, h, name + "_pw1_a", true), ggml_sigmoid(ctx, linear(ctx, h, name + "_pw1_gate", true)));
    ggml_tensor * kernel = ggml_reshape_4d(ctx, m_.tensor(name + "_dw.weight"), conv_kernel_, 1, 1, d_model_);
    h = ggml_reshape_2d(ctx, depthwise(ctx, ggml_reshape_3d(ctx, h, d_model_, t, 1), kernel, 1, (conv_kernel_ - 1) / 2, 0), d_model_, t);
    h = ggml_silu(ctx, ggml_add(ctx, h, m_.tensor(name + "_dw.bias")));
    return ggml_add(ctx, x, linear(ctx, h, name + "_pw2", true));
}

ggml_tensor * Encoder::build(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages) const {
    ggml_context * ctx = g.ctx();
    ggml_tensor * x = subsample(g, features, frames);
    if (stages) stages->subsampled = x;
    const int64_t t = x->ne[1];
    std::vector<int32_t> pos((size_t) t);
    for (int64_t i = 0; i < t; i++) pos[(size_t) i] = (int32_t) i;
    ggml_tensor * positions = g.input(pos, t);
    // CohereAsrV2EncoderBlock: a half-step feed-forward, attention, convolution and another half-step feed-forward,
    // each on a pre-RMSNorm residual, without a norm of the block's output.
    for (int l = 0; l < layers_; l++) {
        const std::string p = "enc.blk." + std::to_string(l) + ".";
        x = feed_forward(ctx, x, p + "ff1");
        x = attention(ctx, x, positions, p + "attn");
        x = convolution(ctx, x, p + "conv");
        x = feed_forward(ctx, x, p + "ff2");
        if (stages) stages->layers.push_back(x);
    }
    x = rms_norm(ctx, x, "enc.norm.weight");
    if (stages) stages->encoded = x;
    return mul_mat(ctx, m_.tensor("bridge.weight"), x);
}

}  // namespace cohere_transcribe
