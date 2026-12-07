#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "model-file.h"

namespace irodori {

/** Maximum number of seed entries permitted in a single dynamic sref blend specification. */
constexpr size_t kMaxSrefBlendSeeds = 64;

/** Parsed and normalized specification of a dynamic sref voice ("sref:<seed>" or "sref:<s1>:<w1>,<s2>:<w2>?t=<temp>"). */
struct SrefVoiceSpec {
    std::vector<std::pair<uint64_t, float>> seed_weights;
    float temperature = 1.0f;

    bool is_single() const { return seed_weights.size() == 1; }
    bool operator==(const SrefVoiceSpec & other) const {
        return temperature == other.temperature && seed_weights == other.seed_weights;
    }
};

/**
 * Parses a dynamic sref voice name ("sref:<seed>", "sref:<s1>:<w1>,<s2>:<w2>", optional "?t=<temp>" or "?temperature=<temp>").
 * Normalizes single-seed weights to 1.0 and blend weights by their sum for canonical cache lookup.
 * Throws Error(Fault::InvalidArgument / OutOfRange, ..., "voice") on invalid syntax or values.
 */
SrefVoiceSpec parse_sref_spec(const std::string & voice);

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
 * CanonicalSpeakerBottleneck decoder: maps a latent code `u` [latent_dim] to [num_tokens, speaker_dim]
 * DiT / DurationPredictor speaker conditioning tokens (row-major, token 0 first).
 * Evaluates deterministically in float32/double on the host CPU so the same GGUF produces bit-for-bit
 * identical speaker tokens across CPU, Metal, Vulkan, and Wasm backends.
 */
class SrefDecoder {
public:
    explicit SrefDecoder(const ModelFile & m);

    int latent_dim() const { return latent_dim_; }
    int num_tokens() const { return num_tokens_; }
    int speaker_dim() const { return speaker_dim_; }

    /** Decodes `u` [latent_dim] deterministically on CPU into row-major [num_tokens * speaker_dim] float32 tokens. */
    std::vector<float> decode(const std::vector<float> & u) const;

private:
    int latent_dim_ = 0;
    int num_tokens_ = 0;
    int speaker_dim_ = 0;
    int hidden_dim_1_ = 0;
    int hidden_dim_2_ = 0;
    bool rms_calibration_ = false;

    std::vector<float> mean_anchor_;
    std::vector<float> fc1_w_, fc1_b_, ln1_w_, ln1_b_;
    std::vector<float> fc2_w_, fc2_b_, ln2_w_, ln2_b_;
    std::vector<float> fc_out_w_, fc_out_b_;
    std::vector<float> rms_scale_;
};

}  // namespace irodori
