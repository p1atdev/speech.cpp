#include "sref.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>

#include "error.h"
#include "ggml-backend.h"
#include "layers.h"

namespace irodori {

namespace {

std::vector<float> read_tensor(const ModelFile & m, const std::string & name) {
    ggml_tensor * t = m.tensor(name);
    std::vector<float> out((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < out.size(); i++) {
        if (!std::isfinite(out[i])) {
            throw Error(Fault::File, "the tensor " + name + " of " + m.path() + " holds a non-finite value; " + m.remedy());
        }
    }
    return out;
}

}  // namespace

SrefPrior::SrefPrior(const ModelFile & m) {
    latent_dim_ = (int) m.u32("irodori-tts.sref.latent_dim");
    num_bands_ = (int) m.u32("irodori-tts.sref.gmm.num_bands");
    num_components_ = (int) m.u32("irodori-tts.sref.gmm.num_components");

    weights_ = read_tensor(m, "sref.prior.gmm.weights");
    means_ = read_tensor(m, "sref.prior.gmm.means");
    stds_ = read_tensor(m, "sref.prior.gmm.stds");

    for (float s : stds_) {
        if (s < 0.0f) {
            throw Error(Fault::File, "sref.prior.gmm.stds of " + m.path() + " holds a negative standard deviation; " + m.remedy());
        }
    }
    for (int b = 0; b < num_bands_; b++) {
        double sum = 0.0;
        for (int c = 0; c < num_components_; c++) {
            const float w = weights_[(size_t) b * num_components_ + c];
            if (w < 0.0f) {
                throw Error(Fault::File, "sref.prior.gmm.weights of " + m.path() + " holds a negative weight; " + m.remedy());
            }
            sum += w;
        }
        if (sum <= 0.0) {
            throw Error(Fault::File, "band " + std::to_string(b) + " of sref.prior.gmm.weights has no positive weight; " + m.remedy());
        }
        for (int c = 0; c < num_components_; c++) {
            weights_[(size_t) b * num_components_ + c] = (float) (weights_[(size_t) b * num_components_ + c] / sum);
        }
    }
}

std::vector<float> SrefPrior::sample_u(uint64_t seed, float temperature) const {
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        throw Error(Fault::OutOfRange, "sref temperature must be finite and non-negative", "temperature");
    }

    std::mt19937_64 rng(seed);
    const double u_band = (double) (rng() >> 11) * 0x1.0p-53;
    const int band = std::min(num_bands_ - 1, (int) (u_band * num_bands_));

    const double u_comp = (double) (rng() >> 11) * 0x1.0p-53;
    int comp = num_components_ - 1;
    int last_positive = 0;
    double cdf = 0.0;
    for (int c = 0; c < num_components_; c++) {
        const double w = weights_[(size_t) band * num_components_ + c];
        if (w > 0.0) last_positive = c;
        cdf += w;
        if (u_comp < cdf && w > 0.0) {
            comp = c;
            break;
        }
        if (c == num_components_ - 1) comp = last_positive;
    }

    const size_t offset = ((size_t) band * num_components_ + comp) * (size_t) latent_dim_;
    const float * mean = means_.data() + offset;
    const float * sd = stds_.data() + offset;

    std::vector<float> out((size_t) latent_dim_);
    constexpr double kTwoPi = 6.283185307179586;
    for (int d = 0; d < latent_dim_; d += 2) {
        // Uniform on (0, 1] and [0, 1): 53 random bits, matching sampler.cpp's gaussian_noise().
        const double u1 = ((rng() >> 11) + 1.0) * 0x1.0p-53;
        const double u2 = (rng() >> 11) * 0x1.0p-53;
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double z0 = r * std::cos(kTwoPi * u2);
        const float v0 = (float) ((double) mean[d] + (double) temperature * z0 * (double) sd[d]);
        if (!std::isfinite(v0)) {
            throw Error(Fault::OutOfRange, "sref sample overflowed for this temperature", "temperature");
        }
        out[(size_t) d] = v0;
        if (d + 1 < latent_dim_) {
            const double z1 = r * std::sin(kTwoPi * u2);
            const float v1 = (float) ((double) mean[d + 1] + (double) temperature * z1 * (double) sd[d + 1]);
            if (!std::isfinite(v1)) {
                throw Error(Fault::OutOfRange, "sref sample overflowed for this temperature", "temperature");
            }
            out[(size_t) d + 1] = v1;
        }
    }
    return out;
}

std::vector<float> SrefPrior::blend_u(const std::vector<std::pair<uint64_t, float>> & seed_weights, float temperature) const {
    if (seed_weights.empty()) {
        throw Error(Fault::InvalidArgument, "sref blend requires at least one seed:weight pair", "voice");
    }
    double w_sum = 0.0;
    for (const auto & sw : seed_weights) {
        if (!std::isfinite(sw.second)) {
            throw Error(Fault::InvalidArgument, "sref blend weight must be finite", "voice");
        }
        w_sum += sw.second;
    }
    if (!std::isfinite(w_sum) || std::fabs(w_sum) <= 1e-12) {
        throw Error(Fault::InvalidArgument, "sum of sref blend weights must be non-zero", "voice");
    }

    std::vector<double> acc((size_t) latent_dim_, 0.0);
    for (const auto & sw : seed_weights) {
        const double norm_w = (double) sw.second / w_sum;
        const std::vector<float> u = sample_u(sw.first, temperature);
        for (int d = 0; d < latent_dim_; d++) {
            acc[(size_t) d] += norm_w * (double) u[(size_t) d];
        }
    }
    std::vector<float> out((size_t) latent_dim_);
    for (int d = 0; d < latent_dim_; d++) {
        const float v = (float) acc[(size_t) d];
        if (!std::isfinite(v)) {
            throw Error(Fault::OutOfRange, "sref blend overflowed for these weights", "voice");
        }
        out[(size_t) d] = v;
    }
    return out;
}

SrefDecoder::SrefDecoder(const ModelFile & m) : m_(m) {
    latent_dim_ = (int) m.u32("irodori-tts.sref.latent_dim");
    num_tokens_ = (int) m.u32("irodori-tts.sref.num_tokens");
    speaker_dim_ = (int) m.u32("irodori-tts.speaker.dim");
    rms_calibration_ = m.boolean("irodori-tts.sref.rms_calibration");
}

ggml_tensor * SrefDecoder::build(Graph & g, const std::vector<float> & u) const {
    if (u.size() != (size_t) latent_dim_) {
        throw Error(Fault::InvalidArgument,
                    "sref latent has " + std::to_string(u.size()) + " values, expected " + std::to_string(latent_dim_));
    }
    for (float v : u) {
        if (!std::isfinite(v)) {
            throw Error(Fault::InvalidArgument, "sref latent holds a non-finite value");
        }
    }

    ggml_context * ctx = g.ctx();
    const Layers l{ctx, m_, 1e-5f};
    auto layer_norm = [&](ggml_tensor * t, const std::string & prefix) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, t, 1e-5f), m_.tensor(prefix + ".weight")), m_.tensor(prefix + ".bias"));
    };

    ggml_tensor * x = g.input(u, latent_dim_, 1);
    x = ggml_silu(ctx, layer_norm(l.linear(x, "sref.dec.fc1"), "sref.dec.ln1"));
    x = ggml_silu(ctx, layer_norm(l.linear(x, "sref.dec.fc2"), "sref.dec.ln2"));
    ggml_tensor * delta = ggml_reshape_2d(ctx, l.linear(x, "sref.dec.fc_out"), speaker_dim_, num_tokens_);
    ggml_tensor * raw = ggml_add(ctx, delta, m_.tensor("sref.dec.mean_anchor"));

    if (!rms_calibration_) return raw;

    ggml_tensor * target_rms = ggml_reshape_2d(ctx, m_.tensor("sref.dec.rms_scale"), 1, num_tokens_);
    return ggml_mul(ctx, ggml_rms_norm(ctx, raw, 1e-6f), target_rms);
}

}  // namespace irodori
