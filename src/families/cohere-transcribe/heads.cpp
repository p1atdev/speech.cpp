#include "heads.h"

#include <string>

namespace cohere_transcribe {

namespace {

const std::string p = "cohere-transcribe.";

/**
 * The convolution of `x` [channels, frames] by `kernel` [width, channels, out] with stride 1, zero padding `pad` on
 * either side and dilation `dilation`, [out, frames'], channel-fastest: the product of the kernel with the input's
 * im2col. ggml_conv_1d() stages its im2col in half precision for a float32 kernel.
 */
ggml_tensor * conv(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int pad, int dilation) {
    ggml_tensor * cols = ggml_im2col(ctx, kernel, ggml_cont(ctx, ggml_transpose(ctx, x)), 1, 0, pad, 0, dilation, 0, false, GGML_TYPE_F32);
    return mul_mat(ctx, ggml_reshape_2d(ctx, kernel, kernel->ne[0] * kernel->ne[1], kernel->ne[2]), ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1]));
}

ggml_tensor * pointwise(ggml_context * ctx, const ModelFile & m, ggml_tensor * x, const std::string & name) {
    return ggml_add(ctx, mul_mat(ctx, m.tensor(name + ".weight"), x), m.tensor(name + ".bias"));
}

}  // namespace

AlignmentHeads::AlignmentHeads(const ModelFile & m)
    : m_(m),
      timestamp_layer_(m.size(p + "alignment.word_timestamp_layer")),
      boundary_layer_(m.size(p + "alignment.word_boundary_layer")),
      mels_(m.size(p + "frontend.n_mels")),
      factor_(m.size(p + "encoder.subsampling_factor")),
      kernel_(m.size(p + "alignment.kernel_size")),
      dilations_(m.i32_array(p + "alignment.dilations")),
      eps_(m.f32(p + "alignment.norm_eps")) {}

HeadLogits AlignmentHeads::build(Graph & g, ggml_tensor * ctc_layer, ggml_tensor * boundary_layer, const std::vector<float> & features,
                                 int64_t frames) const {
    ggml_context * ctx = g.ctx();
    HeadLogits out;
    out.ctc = pointwise(ctx, m_, ctc_layer, "align.ctc");

    // Each encoder frame repeated over the feature frames it subsamples, plus the embedding of each one's place among
    // them, cut to the chunk's feature frames.
    ggml_tensor * proj = pointwise(ctx, m_, boundary_layer, "align.enc_proj");
    const int64_t w = proj->ne[0], encoded = proj->ne[1];
    proj = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, proj, w, 1, encoded), w, factor_, encoded, 1);
    proj = ggml_add(ctx, proj, ggml_reshape_3d(ctx, m_.tensor("align.subframes"), w, factor_, 1));
    proj = ggml_reshape_2d(ctx, proj, w, factor_ * encoded);
    ggml_tensor * x = ggml_view_2d(ctx, proj, w, frames, proj->nb[1], 0);

    ggml_tensor * mel_kernel = m_.tensor("align.mel_proj.weight");
    ggml_tensor * mel = conv(ctx, g.input(features, mels_, frames), mel_kernel, (int) mel_kernel->ne[0] / 2, 1);
    x = ggml_add(ctx, x, ggml_add(ctx, mel, m_.tensor("align.mel_proj.bias")));

    for (size_t i = 0; i < dilations_.size(); i++) {
        const std::string b = "align.blk." + std::to_string(i);
        // A GroupNorm of one group normalizes over every channel and frame at once.
        ggml_tensor * h = ggml_reshape_2d(ctx, ggml_norm(ctx, ggml_reshape_1d(ctx, ggml_cont(ctx, x), w * frames), eps_), w, frames);
        h = ggml_add(ctx, ggml_mul(ctx, h, m_.tensor(b + ".norm.weight")), m_.tensor(b + ".norm.bias"));
        h = ggml_add(ctx, conv(ctx, h, m_.tensor(b + ".conv.weight"), dilations_[i] * (kernel_ / 2), dilations_[i]), m_.tensor(b + ".conv.bias"));
        h = pointwise(ctx, m_, ggml_gelu_erf(ctx, h), b + ".pw");
        x = ggml_add(ctx, x, h);
    }
    out.boundary = pointwise(ctx, m_, x, "align.out");
    return out;
}

}  // namespace cohere_transcribe
