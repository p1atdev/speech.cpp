#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "graph.h"
#include "model-file.h"

namespace irodori {

/**
 * Stage 2 F0-balanced diagonal GMM prior on the aligned speaker bottleneck space.
 * Samples deterministic latent codes `u` from an integer seed, or blends several seeds in latent space.
 * Uses std::mt19937_64 with 53-bit Box-Muller draws for cross-platform determinism across C++ builds
 * (note: same integer seed differs from NumPy's PCG64 in prior_sref.py).
 */
class SrefPrior {
public:
    explicit SrefPrior(const ModelFile & m);

    int latent_dim() const { return latent_dim_; }
    int num_bands() const { return num_bands_; }
    int num_components() const { return num_components_; }

    /** Samples a deterministic latent code [latent_dim] from `seed` at `temperature`. */
    std::vector<float> sample_u(uint64_t seed, float temperature = 1.0f) const;

    /** Weighted average of `sample_u(seed, temperature)` across `(seed, weight)` pairs. */
    std::vector<float> blend_u(const std::vector<std::pair<uint64_t, float>> & seed_weights, float temperature = 1.0f) const;

private:
    int latent_dim_ = 0;
    int num_bands_ = 0;
    int num_components_ = 0;
    // Row-major [num_bands, num_components], normalized per band.
    std::vector<float> weights_;
    // Row-major [num_bands, num_components, latent_dim].
    std::vector<float> means_;
    std::vector<float> stds_;
};

/**
 * CanonicalSpeakerBottleneck decoder: maps a latent code `u` [latent_dim] to [speaker_dim, num_tokens]
 * DiT / DurationPredictor speaker conditioning tokens.
 */
class SrefDecoder {
public:
    explicit SrefDecoder(const ModelFile & m);

    int latent_dim() const { return latent_dim_; }
    int num_tokens() const { return num_tokens_; }
    int speaker_dim() const { return speaker_dim_; }

    /** Builds the decode graph taking `u` [latent_dim, 1] -> [speaker_dim, num_tokens]. */
    ggml_tensor * build(Graph & g, const std::vector<float> & u) const;

private:
    const ModelFile & m_;
    int latent_dim_ = 0;
    int num_tokens_ = 0;
    int speaker_dim_ = 0;
    bool rms_calibration_ = false;
};

}  // namespace irodori
