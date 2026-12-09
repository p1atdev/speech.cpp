#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"
#include "graph.h"
#include "model-file.h"

namespace cohere_transcribe {

/** The encoder's intermediate tensors in a graph, for the checks. */
struct EncoderStages {
    ggml_tensor * subsampled = nullptr;
    /** The output of each conformer layer, before the final norm. */
    std::vector<ggml_tensor *> layers;
    ggml_tensor * encoded = nullptr;
};

/**
 * CohereAsrV2Encoder and the bridge (CohereAsrV2MultiModalProjector) of transformers' cohere_asr_v2, on the frames of
 * one chunk: NeMo's "dw_striding" subsampling with SiLUs, then Macaron conformer layers of pre-RMSNorm half-step SwiGLU
 * feed-forwards, self-attention with per-head RMSNorm of the queries and keys before RoPE, and a convolution module,
 * then a final RMSNorm, and the bridge to the decoder's width.
 *
 * The official encoder masks the frames past each chunk's length, which the feature extractor counts as the samples
 * over the hop, one fewer than its STFT gives, after every convolution of the subsampling. A chunk computed alone on
 * those frames alone gives the same values: a frame of a convolution within the length reads the masked frame where
 * this reads the convolution's zero padding.
 */
class Encoder {
public:
    explicit Encoder(const ModelFile & m);

    /** The encoder's frames of a chunk of `frames` feature frames. */
    int64_t subsampled_frames(int64_t frames) const;

    /**
     * The bridged encoder output [hidden, frames'] of `features`, [frames, mels] row-major, built in `g`; `stages`, when
     * given, gets the intermediate tensors.
     */
    ggml_tensor * build(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages = nullptr) const;

    int d_model() const { return d_model_; }
    int layers() const { return layers_; }

private:
    ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, const std::string & name, bool bias) const;
    ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    ggml_tensor * subsample(Graph & g, const std::vector<float> & features, int64_t frames) const;
    ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    ggml_tensor * attention(ggml_context * ctx, ggml_tensor * x, ggml_tensor * positions, const std::string & name) const;
    ggml_tensor * convolution(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;

    const ModelFile & m_;
    int mels_, d_model_, layers_, heads_, conv_kernel_, sub_layers_;
    float eps_, rope_theta_, ff_scale_;
};

}  // namespace cohere_transcribe
