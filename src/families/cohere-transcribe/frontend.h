#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model-file.h"
#include "nemo-frontend.h"

namespace cohere_transcribe {

/**
 * torch.randn(n, generator=g) on the CPU after g.manual_seed(seed), for n of 16 or more: normal_fill() of
 * aten/src/ATen/native/cpu/DistributionTemplates.h, which draws n uniform floats of 24 bits from the generator's
 * mt19937, turns each 16 of them into normals by Box-Muller in float32, and, where n is not a multiple of 16, draws 16
 * more for the last 16. x86 builds of PyTorch with AVX2 compute the same draws with vectorized logarithms and sines,
 * whose last bits may differ.
 */
std::vector<float> torch_randn(uint64_t seed, size_t n);

/**
 * CohereAsrFeatureExtractor's features of one chunk of audio (transformers' cohere_asr): the dither, a normal draw
 * of torch_randn() seeded with the chunk's length and scaled, added to the samples, then NeMo's pre-emphasis, centred
 * STFT, log-mel power and normalization of each mel bin over the chunk's frames, which NemoFrontend computes.
 */
class Frontend {
public:
    explicit Frontend(const ModelFile & m);

    /** The features of a chunk of mono samples at sample_rate(), [frames, mels] row-major (ggml [mels, frames]). */
    std::vector<float> features(const std::vector<float> & samples) const;

    /** The frames features() gives for that many samples. */
    int64_t frames(size_t samples) const { return nemo_.frames(samples); }

    int sample_rate() const { return nemo_.sample_rate(); }
    int mels() const { return nemo_.mels(); }

private:
    NemoFrontend nemo_;
    float dither_;
};

}  // namespace cohere_transcribe
