#include "sref.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <string>

#include "error.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace irodori {

namespace {

std::vector<float> read_tensor_f32(const ModelFile & m, const std::string & name) {
    ggml_tensor * t = m.tensor(name);
    const int64_t n = ggml_nelements(t);
    std::vector<float> out((size_t) n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    } else {
        const ggml_type_traits * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            throw Error(Fault::File, "the tensor " + name + " of " + m.path() + " has an unsupported type for CPU decoding; " + m.remedy());
        }
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        traits->to_float(raw.data(), out.data(), n);
    }
    for (float v : out) {
        if (!std::isfinite(v)) {
            throw Error(Fault::File, "the tensor " + name + " of " + m.path() + " holds a non-finite value; " + m.remedy());
        }
    }
    return out;
}

uint64_t parse_u64_strict(const std::string & text, const char * input) {
    if (text.empty()) {
        throw Error(Fault::InvalidArgument, "sref seed must not be empty", input);
    }
    uint64_t value = 0;
    for (unsigned char ch : text) {
        if (ch < '0' || ch > '9') {
            throw Error(Fault::InvalidArgument, "sref seed \"" + text + "\" must be a non-negative integer", input);
        }
        const uint64_t digit = (uint64_t) (ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
            throw Error(Fault::OutOfRange, "sref seed \"" + text + "\" exceeds 64-bit unsigned integer range", input);
        }
        value = value * 10 + digit;
    }
    return value;
}

bool is_ascii_decimal(const std::string & text) {
    size_t i = 0;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) i++;
    size_t int_digits = 0;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        int_digits++;
        i++;
    }
    size_t frac_digits = 0;
    if (i < text.size() && text[i] == '.') {
        i++;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            frac_digits++;
            i++;
        }
    }
    if (int_digits == 0 && frac_digits == 0) return false;
    if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        i++;
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) i++;
        size_t exp_digits = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            exp_digits++;
            i++;
        }
        if (exp_digits == 0) return false;
    }
    return i == text.size();
}

bool has_nonzero_digit(const std::string & text) {
    for (char ch : text) {
        if (ch == 'e' || ch == 'E') break;
        if (ch >= '1' && ch <= '9') return true;
    }
    return false;
}

/**
 * Parses an ASCII decimal number into `out_double` and float32 `out_float` using the C locale,
 * independent of the caller's LC_NUMERIC setting. Rejects both overflow and float32 underflow to 0.
 */
void parse_decimal_strict(const std::string & text, const char * what, const char * input, double & out_double, float & out_float) {
    if (!is_ascii_decimal(text)) {
        throw Error(Fault::InvalidArgument, std::string("sref ") + what + " \"" + text + "\" is not a valid decimal number", input);
    }
    std::istringstream iss(text);
    iss.imbue(std::locale::classic());
    double d = 0.0;
    iss >> d;
    if (iss.fail() || !iss.eof() || !std::isfinite(d) || d > (double) std::numeric_limits<float>::max() ||
        d < -(double) std::numeric_limits<float>::max()) {
        throw Error(Fault::OutOfRange, std::string("sref ") + what + " \"" + text + "\" is outside float32 range", input);
    }
    const float f = d == 0.0 ? 0.0f : (float) d;
    if (has_nonzero_digit(text) && (d == 0.0 || f == 0.0f)) {
        throw Error(Fault::OutOfRange, std::string("sref ") + what + " \"" + text + "\" underflows float32", input);
    }
    out_double = d;
    out_float = f;
}

void linear_layer(const float * w, const float * b, const float * x, float * y, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; o++) {
        const float * row = w + (size_t) o * (size_t) in_dim;
        double acc = (double) b[o];
        for (int i = 0; i < in_dim; i++) {
            acc += (double) row[i] * (double) x[i];
        }
        y[o] = (float) acc;
    }
}

void layer_norm_silu(float * x, const float * weight, const float * bias, int dim, double eps) {
    double sum = 0.0;
    for (int i = 0; i < dim; i++) sum += (double) x[i];
    const double mean = sum / (double) dim;
    double sq = 0.0;
    for (int i = 0; i < dim; i++) {
        const double d = (double) x[i] - mean;
        sq += d * d;
    }
    const double inv_std = 1.0 / std::sqrt(sq / (double) dim + eps);
    for (int i = 0; i < dim; i++) {
        const double normed = ((double) x[i] - mean) * inv_std * (double) weight[i] + (double) bias[i];
        x[i] = (float) (normed / (1.0 + std::exp(-normed)));
    }
}

void validate_blend_weights(const std::vector<std::pair<uint64_t, float>> & seed_weights, double & out_sum, const char * input) {
    if (seed_weights.empty()) {
        throw Error(Fault::InvalidArgument, "sref blend requires at least one seed:weight pair", input);
    }
    if (seed_weights.size() > kMaxSrefBlendSeeds) {
        throw Error(Fault::OutOfRange, "sref blend takes at most " + std::to_string(kMaxSrefBlendSeeds) + " seeds", input);
    }
    double w_sum = 0.0;
    double abs_sum = 0.0;
    for (const auto & sw : seed_weights) {
        if (!std::isfinite(sw.second)) {
            throw Error(Fault::InvalidArgument, "sref blend weight must be finite", input);
        }
        w_sum += (double) sw.second;
        abs_sum += std::fabs((double) sw.second);
    }
    if (!std::isfinite(w_sum) || !std::isfinite(abs_sum) || abs_sum <= 0.0 || std::fabs(w_sum) <= 1e-6 * abs_sum) {
        throw Error(Fault::InvalidArgument, "sum of sref blend weights is zero or ill-conditioned", input);
    }
    out_sum = w_sum;
}

}  // namespace

SrefPrior::SrefPrior(const ModelFile & m) {
    latent_dim_ = (int) m.u32("irodori-tts.sref.latent_dim");
    num_bands_ = (int) m.u32("irodori-tts.sref.gmm.num_bands");
    num_components_ = (int) m.u32("irodori-tts.sref.gmm.num_components");

    weights_ = read_tensor_f32(m, "sref.prior.gmm.weights");
    means_ = read_tensor_f32(m, "sref.prior.gmm.means");
    stds_ = read_tensor_f32(m, "sref.prior.gmm.stds");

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
        throw Error(Fault::OutOfRange, "sref temperature must be finite and non-negative", "voice");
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
            throw Error(Fault::OutOfRange, "sref sample overflowed for this temperature", "voice");
        }
        out[(size_t) d] = v0;
        if (d + 1 < latent_dim_) {
            const double z1 = r * std::sin(kTwoPi * u2);
            const float v1 = (float) ((double) mean[d + 1] + (double) temperature * z1 * (double) sd[d + 1]);
            if (!std::isfinite(v1)) {
                throw Error(Fault::OutOfRange, "sref sample overflowed for this temperature", "voice");
            }
            out[(size_t) d + 1] = v1;
        }
    }
    return out;
}

std::vector<float> SrefPrior::blend_u(const std::vector<std::pair<uint64_t, float>> & seed_weights, float temperature) const {
    double w_sum = 0.0;
    validate_blend_weights(seed_weights, w_sum, "voice");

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

SrefDecoder::SrefDecoder(const ModelFile & m) {
    latent_dim_ = (int) m.u32("irodori-tts.sref.latent_dim");
    num_tokens_ = (int) m.u32("irodori-tts.sref.num_tokens");
    speaker_dim_ = (int) m.u32("irodori-tts.speaker.dim");
    hidden_dim_1_ = (int) m.u32("irodori-tts.sref.hidden_dim_1");
    hidden_dim_2_ = (int) m.u32("irodori-tts.sref.hidden_dim_2");
    rms_calibration_ = m.boolean("irodori-tts.sref.rms_calibration");

    mean_anchor_ = read_tensor_f32(m, "sref.dec.mean_anchor");
    fc1_w_ = read_tensor_f32(m, "sref.dec.fc1.weight");
    fc1_b_ = read_tensor_f32(m, "sref.dec.fc1.bias");
    ln1_w_ = read_tensor_f32(m, "sref.dec.ln1.weight");
    ln1_b_ = read_tensor_f32(m, "sref.dec.ln1.bias");
    fc2_w_ = read_tensor_f32(m, "sref.dec.fc2.weight");
    fc2_b_ = read_tensor_f32(m, "sref.dec.fc2.bias");
    ln2_w_ = read_tensor_f32(m, "sref.dec.ln2.weight");
    ln2_b_ = read_tensor_f32(m, "sref.dec.ln2.bias");
    fc_out_w_ = read_tensor_f32(m, "sref.dec.fc_out.weight");
    fc_out_b_ = read_tensor_f32(m, "sref.dec.fc_out.bias");
    if (rms_calibration_) {
        rms_scale_ = read_tensor_f32(m, "sref.dec.rms_scale");
    }
}

std::vector<float> SrefDecoder::decode(const std::vector<float> & u) const {
    if (u.size() != (size_t) latent_dim_) {
        throw Error(Fault::InvalidArgument,
                    "sref latent has " + std::to_string(u.size()) + " values, expected " + std::to_string(latent_dim_),
                    "voice");
    }
    for (float v : u) {
        if (!std::isfinite(v)) {
            throw Error(Fault::InvalidArgument, "sref latent holds a non-finite value", "voice");
        }
    }

    std::vector<float> h1((size_t) hidden_dim_1_);
    linear_layer(fc1_w_.data(), fc1_b_.data(), u.data(), h1.data(), latent_dim_, hidden_dim_1_);
    layer_norm_silu(h1.data(), ln1_w_.data(), ln1_b_.data(), hidden_dim_1_, 1e-5);

    std::vector<float> h2((size_t) hidden_dim_2_);
    linear_layer(fc2_w_.data(), fc2_b_.data(), h1.data(), h2.data(), hidden_dim_1_, hidden_dim_2_);
    layer_norm_silu(h2.data(), ln2_w_.data(), ln2_b_.data(), hidden_dim_2_, 1e-5);

    const int out_size = num_tokens_ * speaker_dim_;
    std::vector<float> out((size_t) out_size);
    linear_layer(fc_out_w_.data(), fc_out_b_.data(), h2.data(), out.data(), hidden_dim_2_, out_size);

    for (int i = 0; i < out_size; i++) {
        out[(size_t) i] = (float) ((double) out[(size_t) i] + (double) mean_anchor_[(size_t) i]);
    }

    if (rms_calibration_) {
        for (int t = 0; t < num_tokens_; t++) {
            float * row = out.data() + (size_t) t * (size_t) speaker_dim_;
            double sq = 0.0;
            for (int c = 0; c < speaker_dim_; c++) {
                const double val = (double) row[c];
                sq += val * val;
            }
            const double scale = (double) rms_scale_[(size_t) t] / std::sqrt(sq / (double) speaker_dim_ + 1e-6);
            for (int c = 0; c < speaker_dim_; c++) {
                row[c] = (float) ((double) row[c] * scale);
            }
        }
    }

    for (float v : out) {
        if (!std::isfinite(v)) {
            throw Error(Fault::OutOfRange, "sref decoder output overflowed to a non-finite value", "voice");
        }
    }
    return out;
}

SrefVoiceSpec parse_sref_spec(const std::string & voice) {
    constexpr const char * kPrefix = "sref:";
    if (voice.rfind(kPrefix, 0) != 0) {
        throw Error(Fault::InvalidArgument, "dynamic sref voice must start with \"sref:\"", "voice");
    }
    const std::string rest = voice.substr(5);
    if (rest.empty()) {
        throw Error(Fault::InvalidArgument, "sref voice \"" + voice + "\" is missing a seed", "voice");
    }

    const size_t q_pos = rest.find('?');
    const std::string body = q_pos == std::string::npos ? rest : rest.substr(0, q_pos);
    if (body.empty()) {
        throw Error(Fault::InvalidArgument, "sref voice \"" + voice + "\" is missing a seed", "voice");
    }

    SrefVoiceSpec spec;
    if (q_pos != std::string::npos) {
        const std::string query = rest.substr(q_pos + 1);
        if (query.empty() || query.find('?') != std::string::npos) {
            throw Error(Fault::InvalidArgument, "sref voice \"" + voice + "\" has an invalid query string", "voice");
        }
        bool has_temp = false;
        size_t start = 0;
        while (start <= query.size()) {
            const size_t amp = query.find('&', start);
            const std::string param = amp == std::string::npos ? query.substr(start) : query.substr(start, amp - start);
            const size_t eq = param.find('=');
            if (param.empty() || eq == std::string::npos || eq == 0 || eq + 1 == param.size()) {
                throw Error(Fault::InvalidArgument, "sref query parameter \"" + param + "\" must be key=value", "voice");
            }
            const std::string key = param.substr(0, eq);
            const std::string val = param.substr(eq + 1);
            if (key != "t" && key != "temperature") {
                throw Error(Fault::InvalidArgument, "unknown sref parameter \"" + key + "\"; supported parameter is t", "voice");
            }
            if (has_temp) {
                throw Error(Fault::InvalidArgument, "duplicate sref temperature parameter", "voice");
            }
            has_temp = true;
            double temp_d = 0.0;
            float temp_f = 0.0f;
            parse_decimal_strict(val, "temperature", "voice", temp_d, temp_f);
            if (temp_d < 0.0 || std::signbit(temp_d)) {
                throw Error(Fault::OutOfRange, "sref temperature must be non-negative", "voice");
            }
            spec.temperature = temp_f;
            if (amp == std::string::npos) break;
            start = amp + 1;
        }
    }

    size_t start = 0;
    while (start <= body.size()) {
        const size_t comma = body.find(',', start);
        const std::string item = comma == std::string::npos ? body.substr(start) : body.substr(start, comma - start);
        if (item.empty()) {
            throw Error(Fault::InvalidArgument, "sref voice \"" + voice + "\" has an empty seed entry", "voice");
        }
        if (spec.seed_weights.size() >= kMaxSrefBlendSeeds) {
            throw Error(Fault::OutOfRange, "sref blend takes at most " + std::to_string(kMaxSrefBlendSeeds) + " seeds", "voice");
        }
        const size_t colon = item.find(':');
        uint64_t seed = 0;
        float weight = 1.0f;
        if (colon == std::string::npos) {
            seed = parse_u64_strict(item, "voice");
        } else {
            if (item.find(':', colon + 1) != std::string::npos) {
                throw Error(Fault::InvalidArgument, "sref blend entry \"" + item + "\" must be seed or seed:weight", "voice");
            }
            seed = parse_u64_strict(item.substr(0, colon), "voice");
            double w_d = 0.0;
            parse_decimal_strict(item.substr(colon + 1), "blend weight", "voice", w_d, weight);
        }
        spec.seed_weights.emplace_back(seed, weight);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }

    double w_sum = 0.0;
    validate_blend_weights(spec.seed_weights, w_sum, "voice");
    if (spec.seed_weights.size() == 1) {
        spec.seed_weights[0].second = 1.0f;
    } else {
        for (auto & sw : spec.seed_weights) {
            const float norm_w = (float) ((double) sw.second / w_sum);
            sw.second = norm_w == 0.0f ? 0.0f : norm_w;
        }
    }
    return spec;
}

}  // namespace irodori
