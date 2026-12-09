#include "frontend.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace cohere_transcribe {

namespace {

/** normal_fill_16(): eight pairs of uniforms, data[j] and data[j + 8], into eight pairs of normals, in float32. */
void normal_fill_16(float * data) {
    for (int j = 0; j < 8; j++) {
        const float u1 = 1 - data[j];
        const float u2 = data[j + 8];
        const float radius = std::sqrt(-2 * std::log(u1));
        const float theta = (float) (2.0f * 3.14159265358979323846 * u2);
        data[j] = radius * std::cos(theta);
        data[j + 8] = radius * std::sin(theta);
    }
}

}  // namespace

std::vector<float> torch_randn(uint64_t seed, size_t n) {
    if (n < 16) throw std::logic_error("torch_randn() follows torch's draw of 16 or more values");
    // CPUGeneratorImpl seeds its mt19937 with the low 32 bits of the seed; uniform_real_distribution<float> keeps the
    // low 24 bits of a draw.
    std::mt19937 engine((uint32_t) seed);
    const auto uniform = [&] { return (float) (engine() & ((1u << 24) - 1)) * (1.0f / (float) (1u << 24)); };
    std::vector<float> data(n);
    for (size_t i = 0; i < n; i++) data[i] = uniform();
    for (size_t i = 0; i + 16 <= n; i += 16) normal_fill_16(&data[i]);
    if (n % 16 != 0) {
        float * last = &data[n - 16];
        for (int i = 0; i < 16; i++) last[i] = uniform();
        normal_fill_16(last);
    }
    return data;
}

Frontend::Frontend(const ModelFile & m)
    : nemo_(m, "cohere-transcribe.", true), dither_(m.f32("cohere-transcribe.frontend.dither")) {}

std::vector<float> Frontend::features(const std::vector<float> & samples) const {
    std::vector<float> dithered(samples);
    // _apply_dither() seeds its generator with the chunk's length and adds dither times each draw, in float32. A chunk
    // too short for the draw is refused by NemoFrontend for having too few frames.
    if (dither_ > 0 && samples.size() >= 16) {
        const std::vector<float> noise = torch_randn(samples.size(), samples.size());
        for (size_t i = 0; i < samples.size(); i++) dithered[i] += dither_ * noise[i];
    }
    return nemo_.features(dithered);
}

}  // namespace cohere_transcribe
