// Checks the sref bottleneck decoder, GMM prior, and dynamic voice spec parser of Irodori-TTS:
// 1. SrefDecoder::decode(u) output against PyTorch CanonicalSpeakerBottleneck.decode(u) dumps (sref_u_<i>.npy -> sref_tokens_<i>.npy).
// 2. SrefPrior deterministic sampling, temperature=0 component-mean snapping, band coverage, and latent blending.
// 3. parse_sref_spec() syntax, locale independence, canonical normalization, and boundary error handling.
//
// usage: irodori-sref-check <model.gguf> <sref dump dir> [gpu|cpu|device name] [--synth <seed> <out.wav>]

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "error.h"
#include "irodori-tts/layout.h"
#include "irodori-tts/sref.h"
#include "irodori-tts/synthesizer.h"
#include "npy.h"
#include "wav.h"
#include "weight-types.h"

using namespace irodori;

namespace {

template <typename Fn>
bool expect_error(Fn && fn, Fault expected_fault, const std::string & expected_input, const char * label) {
    try {
        fn();
    } catch (const Error & e) {
        if (e.fault() != expected_fault) {
            std::fprintf(stderr, "FAIL: %s threw wrong Fault (%d != %d): %s\n", label, (int) e.fault(), (int) expected_fault, e.what());
            return false;
        }
        if (e.input() != expected_input) {
            std::fprintf(stderr, "FAIL: %s threw wrong input (\"%s\" != \"%s\"): %s\n", label, e.input().c_str(), expected_input.c_str(), e.what());
            return false;
        }
        return true;
    }
    std::fprintf(stderr, "FAIL: %s did not throw Error\n", label);
    return false;
}

bool check_prior_properties(const ModelFile & model, const SrefPrior & prior) {
    bool ok = true;

    // 1. Determinism across repeated calls.
    const std::vector<float> u1 = prior.sample_u(12345, 1.0f);
    const std::vector<float> u2 = prior.sample_u(12345, 1.0f);
    const std::vector<float> u3 = prior.sample_u(12346, 1.0f);
    if (u1.size() != (size_t) prior.latent_dim() || u1 != u2 || u1 == u3) {
        std::fprintf(stderr, "FAIL: SrefPrior determinism check\n");
        ok = false;
    }

    // 2. Temperature = 0.0 must snap exactly to a GMM component mean with positive weight.
    ggml_tensor * weights_t = model.tensor("sref.prior.gmm.weights");
    std::vector<float> all_weights((size_t) ggml_nelements(weights_t));
    ggml_backend_tensor_get(weights_t, all_weights.data(), 0, ggml_nbytes(weights_t));

    ggml_tensor * means_t = model.tensor("sref.prior.gmm.means");
    std::vector<float> all_means((size_t) ggml_nelements(means_t));
    ggml_backend_tensor_get(means_t, all_means.data(), 0, ggml_nbytes(means_t));

    const int d = prior.latent_dim();
    const int n_comp_total = prior.num_bands() * prior.num_components();
    std::set<int> bands_hit;
    for (uint64_t s = 0; s < 64; s++) {
        const std::vector<float> u0 = prior.sample_u(s, 0.0f);
        int matched = -1;
        for (int idx = 0; idx < n_comp_total; idx++) {
            if (all_weights[(size_t) idx] <= 0.0f) continue;
            const Diff diff = compare(u0.data(), all_means.data() + (size_t) idx * d, (size_t) d);
            if (diff.max_abs < 1e-6) {
                matched = idx;
                break;
            }
        }
        if (matched < 0) {
            std::fprintf(stderr, "FAIL: temperature=0 sample for seed %llu did not match any active GMM mean\n", (unsigned long long) s);
            ok = false;
            break;
        }
        bands_hit.insert(matched / prior.num_components());
    }
    if ((int) bands_hit.size() != prior.num_bands()) {
        std::fprintf(stderr, "FAIL: expected all %d F0 bands hit over 64 seeds, got %zu\n", prior.num_bands(), bands_hit.size());
        ok = false;
    }

    // 3. Blend checks: unnormalized and tiny weights normalize properly, and a:1,b:0 equals a.
    const std::vector<float> ua = prior.sample_u(256, 1.0f);
    const std::vector<float> ub = prior.sample_u(4096, 1.0f);
    const std::vector<float> b_only_a = prior.blend_u({{256, 2.0f}, {4096, 0.0f}}, 1.0f);
    const Diff d_only_a = compare(b_only_a, ua);
    if (d_only_a.max_abs > 1e-6) {
        std::fprintf(stderr, "FAIL: blend(256:2, 4096:0) differed from seed 256 by %.3e\n", d_only_a.max_abs);
        ok = false;
    }
    const std::vector<float> b_mid = prior.blend_u({{256, 0.5f}, {4096, 0.5f}}, 1.0f);
    const std::vector<float> b_scaled = prior.blend_u({{256, 2.5f}, {4096, 2.5f}}, 1.0f);
    const std::vector<float> b_tiny = prior.blend_u({{256, 1e-13f}, {4096, 1e-13f}}, 1.0f);
    std::vector<float> want_mid((size_t) d);
    for (int i = 0; i < d; i++) want_mid[(size_t) i] = 0.5f * ua[(size_t) i] + 0.5f * ub[(size_t) i];
    if (compare(b_mid, want_mid).max_abs > 1e-6 || compare(b_scaled, want_mid).max_abs > 1e-6 || compare(b_tiny, want_mid).max_abs > 1e-6) {
        std::fprintf(stderr, "FAIL: blend weight normalization mismatch\n");
        ok = false;
    }

    // 4. Error handling on invalid inputs (always naming "voice").
    ok &= expect_error([&] { prior.sample_u(0, -0.1f); }, Fault::OutOfRange, "voice", "negative temperature");
    ok &= expect_error([&] { prior.sample_u(0, std::numeric_limits<float>::quiet_NaN()); }, Fault::OutOfRange, "voice", "NaN temperature");
    ok &= expect_error([&] { prior.sample_u(0, std::numeric_limits<float>::infinity()); }, Fault::OutOfRange, "voice", "+inf temperature");
    ok &= expect_error([&] {
        for (uint64_t s = 0; s < 32; s++) prior.sample_u(s, std::numeric_limits<float>::max());
    }, Fault::OutOfRange, "voice", "overflowing temperature");
    ok &= expect_error([&] { prior.blend_u({}); }, Fault::InvalidArgument, "voice", "empty blend");
    ok &= expect_error([&] { prior.blend_u({{1, 1.0f}, {2, -1.0f}}); }, Fault::InvalidArgument, "voice", "zero-sum blend");
    ok &= expect_error([&] { prior.blend_u({{1, std::numeric_limits<float>::quiet_NaN()}}); }, Fault::InvalidArgument, "voice", "NaN blend weight");

    std::printf("SrefPrior property checks: %s (bands hit: %zu/%d)\n", ok ? "PASS" : "FAIL", bands_hit.size(), prior.num_bands());
    return ok;
}

bool check_parse_sref_spec() {
    bool ok = true;

    const SrefVoiceSpec single = parse_sref_spec("sref:12345");
    if (!single.is_single() || single.seed_weights[0].first != 12345 || single.seed_weights[0].second != 1.0f ||
        single.temperature != 1.0f) {
        std::fprintf(stderr, "FAIL: parse_sref_spec(\"sref:12345\")\n");
        ok = false;
    }
    if (!(parse_sref_spec("sref:12345:2.5") == single) || !(parse_sref_spec("sref:12345?t=1.0") == single)) {
        std::fprintf(stderr, "FAIL: canonical equality for single sref spec\n");
        ok = false;
    }

    const SrefVoiceSpec blend = parse_sref_spec("sref:256:0.5,4096:0.25?t=0.8");
    const SrefVoiceSpec blend_unnorm = parse_sref_spec("sref:256:2.0,4096:1.0?t=0.8");
    if (!(blend == blend_unnorm) || blend.seed_weights.size() != 2 || blend.seed_weights[0].first != 256 ||
        std::fabs(blend.seed_weights[0].second - (2.0f / 3.0f)) > 1e-6f || blend.seed_weights[1].first != 4096 ||
        std::fabs(blend.seed_weights[1].second - (1.0f / 3.0f)) > 1e-6f || std::fabs(blend.temperature - 0.8f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: parse_sref_spec blend canonicalization with query\n");
        ok = false;
    }

    const SrefVoiceSpec implicit = parse_sref_spec("sref:0,42?temperature=0");
    if (implicit.seed_weights.size() != 2 || implicit.seed_weights[0].first != 0 || implicit.seed_weights[0].second != 0.5f ||
        implicit.seed_weights[1].first != 42 || implicit.seed_weights[1].second != 0.5f || implicit.temperature != 0.0f) {
        std::fprintf(stderr, "FAIL: parse_sref_spec implicit weights / temperature=0\n");
        ok = false;
    }

    const SrefVoiceSpec u64_max = parse_sref_spec("sref:18446744073709551615");
    if (u64_max.seed_weights[0].first != std::numeric_limits<uint64_t>::max()) {
        std::fprintf(stderr, "FAIL: parse_sref_spec UINT64_MAX\n");
        ok = false;
    }

    const SrefVoiceSpec tiny_blend = parse_sref_spec("sref:1:1e-13,2:1e-13");
    if (std::fabs(tiny_blend.seed_weights[0].second - 0.5f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: parse_sref_spec tiny blend weights\n");
        ok = false;
    }
    const SrefVoiceSpec neg_zero_temp = parse_sref_spec("sref:1?t=0.0");
    if (neg_zero_temp.temperature != 0.0f || std::signbit(neg_zero_temp.temperature)) {
        std::fprintf(stderr, "FAIL: parse_sref_spec +0.0 temp\n");
        ok = false;
    }

    // Locale-independence check when LC_NUMERIC uses comma (if installed; harmless otherwise).
    const char * prev_locale = std::setlocale(LC_NUMERIC, nullptr);
    const std::string saved_locale = prev_locale ? prev_locale : "C";
    std::setlocale(LC_NUMERIC, "de_DE.UTF-8");
    const SrefVoiceSpec dot_parsed = parse_sref_spec("sref:1?t=0.75");
    if (std::fabs(dot_parsed.temperature - 0.75f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: parse_sref_spec dot decimal under LC_NUMERIC\n");
        ok = false;
    }
    ok &= expect_error([] { parse_sref_spec("sref:1?t=0,75"); }, Fault::InvalidArgument, "voice", "comma decimal rejected");
    std::setlocale(LC_NUMERIC, saved_locale.c_str());

    // Syntax & boundary rejections.
    ok &= expect_error([] { parse_sref_spec("none"); }, Fault::InvalidArgument, "voice", "missing sref: prefix");
    ok &= expect_error([] { parse_sref_spec("sref:"); }, Fault::InvalidArgument, "voice", "empty sref body");
    ok &= expect_error([] { parse_sref_spec("sref:?t=1"); }, Fault::InvalidArgument, "voice", "empty sref body before query");
    ok &= expect_error([] { parse_sref_spec("sref:123?"); }, Fault::InvalidArgument, "voice", "empty query");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=1?"); }, Fault::InvalidArgument, "voice", "duplicate ?");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=1&"); }, Fault::InvalidArgument, "voice", "trailing &");
    ok &= expect_error([] { parse_sref_spec("sref:123?foo=1"); }, Fault::InvalidArgument, "voice", "unknown query key");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=1&t=2"); }, Fault::InvalidArgument, "voice", "duplicate temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=-0.1"); }, Fault::OutOfRange, "voice", "negative query temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=-0.0"); }, Fault::OutOfRange, "voice", "-0.0 query temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=-1e-50"); }, Fault::OutOfRange, "voice", "-1e-50 underflow negative temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=1e-50"); }, Fault::OutOfRange, "voice", "1e-50 float32 underflow");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=1e-400"); }, Fault::OutOfRange, "voice", "1e-400 double underflow");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=1e39"); }, Fault::OutOfRange, "voice", "1e39 float overflow");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=nan"); }, Fault::InvalidArgument, "voice", "NaN query temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=inf"); }, Fault::InvalidArgument, "voice", "+inf query temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t=-inf"); }, Fault::InvalidArgument, "voice", "-inf query temperature");
    ok &= expect_error([] { parse_sref_spec("sref:123?t= 1.0"); }, Fault::InvalidArgument, "voice", "leading space in temperature");
    ok &= expect_error([] { parse_sref_spec("sref:-1"); }, Fault::InvalidArgument, "voice", "negative seed");
    ok &= expect_error([] { parse_sref_spec("sref:+1"); }, Fault::InvalidArgument, "voice", "plus sign seed");
    ok &= expect_error([] { parse_sref_spec("sref:12abc"); }, Fault::InvalidArgument, "voice", "trailing garbage in seed");
    ok &= expect_error([] { parse_sref_spec("sref:18446744073709551616"); }, Fault::OutOfRange, "voice", "u64 overflow seed");
    ok &= expect_error([] { parse_sref_spec("sref:1,"); }, Fault::InvalidArgument, "voice", "trailing comma");
    ok &= expect_error([] { parse_sref_spec("sref:1:"); }, Fault::InvalidArgument, "voice", "trailing colon");
    ok &= expect_error([] { parse_sref_spec("sref::1"); }, Fault::InvalidArgument, "voice", "empty seed before colon");
    ok &= expect_error([] { parse_sref_spec("sref:1:0.5:0.5"); }, Fault::InvalidArgument, "voice", "extra colon");
    ok &= expect_error([] { parse_sref_spec("sref:1:1,2:-1"); }, Fault::InvalidArgument, "voice", "zero weight sum");
    ok &= expect_error([] { parse_sref_spec("sref:1:1e30,2:-1e30,3:1e-11"); }, Fault::InvalidArgument, "voice", "catastrophic cancellation blend");
    ok &= expect_error([] { parse_sref_spec("sref:1:0x1p0"); }, Fault::InvalidArgument, "voice", "hex float weight");

    std::string too_many = "sref:0";
    for (size_t i = 1; i <= kMaxSrefBlendSeeds; i++) too_many += "," + std::to_string(i);
    ok &= expect_error([&] { parse_sref_spec(too_many); }, Fault::OutOfRange, "voice", "excessive blend seeds");

    std::printf("parse_sref_spec tests: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool check_decoder_errors(const SrefDecoder & decoder) {
    bool ok = true;
    ok &= expect_error([&] {
        decoder.decode(std::vector<float>((size_t) decoder.latent_dim() - 1, 0.0f));
    }, Fault::InvalidArgument, "voice", "decoder wrong latent dim");
    ok &= expect_error([&] {
        std::vector<float> bad((size_t) decoder.latent_dim(), 0.0f);
        bad[0] = std::numeric_limits<float>::quiet_NaN();
        decoder.decode(bad);
    }, Fault::InvalidArgument, "voice", "decoder NaN latent");
    ok &= expect_error([&] {
        std::vector<float> big((size_t) decoder.latent_dim(), std::numeric_limits<float>::max());
        decoder.decode(big);
    }, Fault::OutOfRange, "voice", "decoder overflowing latent");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <sref dump dir> [gpu|cpu|device name] [--synth <seed> <out.wav>]\n", args[0].c_str());
        return 2;
    }
    try {
        std::string device_arg;
        std::optional<uint64_t> synth_seed;
        std::string synth_out;
        for (size_t i = 3; i < args.size(); i++) {
            if (args[i] == "--synth") {
                if (i + 2 >= args.size()) {
                    std::fprintf(stderr, "--synth requires <seed> <out.wav>\n");
                    return 2;
                }
                const std::string & seed_str = args[i + 1];
                if (seed_str.empty() || seed_str[0] == '-') {
                    std::fprintf(stderr, "--synth seed must be a non-negative integer, got %s\n", seed_str.c_str());
                    return 2;
                }
                size_t pos = 0;
                synth_seed = std::stoull(seed_str, &pos, 10);
                if (pos != seed_str.size()) {
                    std::fprintf(stderr, "--synth seed must be an integer, got %s\n", seed_str.c_str());
                    return 2;
                }
                synth_out = args[i + 2];
                i += 2;
            } else if (device_arg.empty()) {
                device_arg = args[i];
            } else {
                std::fprintf(stderr, "unexpected argument: %s\n", args[i].c_str());
                return 2;
            }
        }
        if (!takes_weights(args[1], model_layout, {"F32", "F16", "Q8_0", "Q6_K", "Q5_K", "Q4_K"},
                           "its bounds are those measured with them")) {
            return 2;
        }
        ggml_backend_t backend = init_backend(device_arg);
        std::printf("backend: %s\n", ggml_backend_name(backend));

        bool ok = true;
        {
            const ModelFile model(args[1], backend, model_layout);
            if (!model.boolean("irodori-tts.sref")) {
                std::fprintf(stderr, "%s does not hold sref weights\n", args[1].c_str());
                ggml_backend_free(backend);
                return 2;
            }
            const SrefPrior prior(model);
            const SrefDecoder decoder(model);

            ok &= check_prior_properties(model, prior);
            ok &= check_parse_sref_spec();
            ok &= check_decoder_errors(decoder);

            const std::filesystem::path dir = std::filesystem::u8path(args[2]);
            std::vector<std::filesystem::path> u_files;
            for (const auto & e : std::filesystem::directory_iterator(dir)) {
                const std::string name = e.path().filename().u8string();
                if (name.rfind("sref_u_", 0) == 0 && e.path().extension() == ".npy") {
                    u_files.push_back(e.path());
                }
            }
            std::sort(u_files.begin(), u_files.end());
            if (u_files.empty()) {
                std::fprintf(stderr, "no sref_u_*.npy files found in %s\n", args[2].c_str());
                ggml_backend_free(backend);
                return 2;
            }

            // SrefDecoder runs deterministically on the host CPU in float32/double regardless of backend.
            const std::string wt = read_identity(model).weight_type;
            const double min_snr = wt == "F32" ? 90.0 : wt == "F16" ? 45.0 : 25.0;
            for (const auto & u_path : u_files) {
                const std::string fname = u_path.filename().u8string();
                const std::string suffix = fname.substr(std::string("sref_u_").size());
                const std::filesystem::path tok_path = dir / ("sref_tokens_" + suffix);
                const Npy u_npy = read_npy(u_path.u8string());
                const Npy tok_npy = read_npy(tok_path.u8string());

                const std::vector<float> got = decoder.decode(u_npy.f32);
                const Diff d = compare(got, tok_npy.f32);
                print_diff("sref decode " + suffix, d);
                ok = ok && d.snr_db > min_snr && got.size() == tok_npy.f32.size();
            }
        }

        if (synth_seed && ok) {
            Synthesizer synth(args[1], backend);
            if (!synth.has_sref()) {
                std::fprintf(stderr, "FAIL: Synthesizer::has_sref() returned false\n");
                ok = false;
            } else {
                const Voice v = synth.voice_from_sref(*synth_seed, 1.0f);
                const Voice vb = synth.voice_from_sref_blend({{*synth_seed, 0.5f}, {*synth_seed + 1, 0.5f}}, 1.0f);
                if (v.speaker_tokens <= 0 || vb.speaker_tokens != v.speaker_tokens || vb.speaker.size() != v.speaker.size()) {
                    std::fprintf(stderr, "FAIL: Synthesizer sref voice dimensions invalid\n");
                    ok = false;
                }
                Request req;
                req.text = "こんにちは。これは音声参照テストです。";
                req.seed = 42;
                req.steps = 8;
                std::vector<float> audio;
                Stats stats;
                synth.synthesize(req, v, [&](const float * s, size_t n) {
                    audio.insert(audio.end(), s, s + n);
                    return true;
                }, &stats);
                const bool finite = std::all_of(audio.begin(), audio.end(), [](float x) { return std::isfinite(x); });
                std::printf("Synthesizer::voice_from_sref(%llu) -> %zu samples (%.2f s), finite=%s\n",
                            (unsigned long long) *synth_seed, audio.size(),
                            (double) audio.size() / synth.sample_rate(), finite ? "yes" : "no");
                ok = ok && !audio.empty() && finite;
                if (ok) write_wav(synth_out, audio, synth.sample_rate());
            }
        }

        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
