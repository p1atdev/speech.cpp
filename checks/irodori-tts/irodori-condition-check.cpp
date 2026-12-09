// Checks the latent encoders and the duration predictor of Irodori-TTS against the official implementation on every
// dump of reference/irodori-tts/dump.py or reference/irodori-tts-v5/dump.py made with the file's model, each stage from
// the dump's own inputs: the reference latent for the speaker encoder; for a continuation, its recording brought to the
// codec's loudness and encoded, and the history the DiT is conditioned on for the prefix encoder; and the text,
// speaker, caption and style conditions for the duration predictor, the null speaker for a dump without a reference,
// the embedding's first token for one of an embedding, and v4's null caption for one without instructions. v5's
// predictor reads the text alone, whose condition a continuation's dump does not hold; the check encodes it from the
// dump's tokens, as irodori-text-check checks the encoder. The length is checked against the frames the official runtime
// synthesized, with the dump's seconds, duration scale and speed: a dump with fixed seconds has no prediction, and only
// its length is checked.
//
// usage: irodori-condition-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "irodori-dumps.h"
#include "irodori-tts/codec.h"
#include "irodori-tts/duration.h"
#include "irodori-tts/latent-encoder.h"
#include "irodori-tts/layout.h"
#include "irodori-tts/loudness.h"
#include "irodori-tts/text-encoder.h"
#include "npy.h"
#include "weight-types.h"

using namespace irodori;

namespace {

/** The input [width, rows] of a dump's [rows, width] array. */
ggml_tensor * input_of(Graph & g, const Npy & a) {
    return g.input(a.f32, a.shape[1], a.shape[0]);
}

/**
 * Checks a latent encoder on `latent` against the dump's output before its norm and after it, the latter with the
 * mean prepended where `summary` says so; true when the normed states are within the bound.
 */
bool check_encoder(const LatentEncoder & encoder, const std::vector<float> & latent, const Npy & encoded_ref, const Npy & state_ref, bool summary,
                   const std::string & name, ggml_backend_t backend, ggml_gallocr_t allocr) {
    Graph g;
    ggml_tensor * encoded = nullptr;
    ggml_tensor * state = encoder.build(g, latent, &encoded);
    if (summary) state = LatentEncoder::with_summary(g, state);
    g.output(encoded);
    g.output(state);
    g.compute(backend, allocr);
    print_diff("  " + name + " encoder", compare(Graph::read(encoded), encoded_ref.f32));
    const Diff ds = compare(Graph::read(state), state_ref.f32);
    print_diff("  " + name + " condition", ds);
    // Measured on an Apple M5: 111 dB on the CPU in F32, 47 dB on Metal, 50 dB with F16 weights and 25 dB with Q8_0. A
    // wrong operation falls far below this bound.
    return ds.snr_db > 20;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], model_layout, {"F32", "F16", "Q8_0"},
                           "its bounds are those measured with them")) {
            return 2;
        }
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        const ModelFile model(args[1], backend, model_layout);
        const LatentEncoder speaker(model, "speaker");
        const DurationPredictor duration(model);
        const TextEncoder text_encoder(model);
        const bool null_speaker = model.boolean("irodori-tts.duration.null_speaker");
        const bool caption = model.boolean("irodori-tts.caption_condition"), style = model.boolean("irodori-tts.style_condition");
        std::optional<LatentEncoder> prefix;
        std::optional<Codec> codec;
        if (model.boolean("irodori-tts.prefix_condition")) {
            prefix.emplace(model, "prefix");
            codec.emplace(model, backend);
        }
        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));

        const std::vector<IrodoriDump> dumps = irodori_dumps(args[2], model.str("general.source.repo_url"), "dit_t.npy");
        bool ok = !dumps.empty();
        for (const IrodoriDump & d : dumps) {
            std::printf("%s\n", d.dir().filename().u8string().c_str());
            if (!d.reference() && !null_speaker) {
                std::printf("  skipped: the file lacks the null speaker that a request without a reference speaks with\n");
                continue;
            }
            if (d.caption() && !caption) {
                std::printf("  skipped: the file lacks the caption's encoder that instructions need\n");
                continue;
            }
            std::vector<float> summary;
            if (d.embedding()) {
                // An embedding is the speaker condition itself; its first token is the speaker's summary.
                const Npy state = read_npy(d.file("speaker_state.npy").u8string());
                summary.assign(state.f32.begin(), state.f32.begin() + state.shape[1]);
            } else if (d.reference()) {
                const Npy state_ref = read_npy(d.file("speaker_state.npy").u8string());
                ok = check_encoder(speaker, read_npy(d.file("ref_latent.npy").u8string()).f32, read_npy(d.file("speaker_encoded.npy").u8string()),
                                   state_ref, true, "speaker", backend, allocr) &&
                     ok;
                summary.assign(state_ref.f32.begin(), state_ref.f32.begin() + state_ref.shape[1]);
            }
            const bool continuation = d.has("prefix_state.npy");
            if (continuation) {
                if (d.has("continuation_wav.npy")) {
                    // The runtime brings a continuation's recording to the codec's loudness before it encodes it.
                    const Npy wav = read_npy(d.file("continuation_wav.npy").u8string());
                    const std::vector<float> latent =
                        codec->encode(normalize_loudness(wav.f32, codec->sample_rate(), model.f32("irodori-tts.prefix.lufs")));
                    const Diff dl = compare(latent, read_npy(d.file("continuation_latent.npy").u8string()).f32);
                    print_diff("  continuation's latent", dl);
                    // Measured on an Apple M5: as irodori-codec-check's encoder. A wrong loudness falls far below.
                    ok = ok && dl.snr_db > 20;
                }
                ok = check_encoder(*prefix, read_npy(d.file("prefix_latent.npy").u8string()).f32, read_npy(d.file("prefix_encoded.npy").u8string()),
                                   read_npy(d.file("prefix_state.npy").u8string()), false, "prefix", backend, allocr) &&
                     ok;
            }
            const LengthOptions options = d.length();
            const int want = (int) d.number("latent_frames", -1);
            if (options.fixed()) {
                const int frames = duration.length(options, 0, continuation).frames;
                std::printf("  length: %g s at speed %g, %d frames (official %d)\n", options.seconds, options.speed, frames, want);
                ok = ok && frames == want;
                continue;
            }
            const Npy log_frames = read_npy(d.file("duration_log_frames.npy").u8string());
            // v4's dumps predate duration_ids: its predictor reads the tokens the model is conditioned on.
            const bool own_ids = d.has("duration_ids.npy");
            const Npy ids = read_npy(d.file(own_ids ? "duration_ids.npy" : "input_ids.npy").u8string());
            Graph g;
            ggml_tensor * text_state = continuation ? text_encoder.build(g, ids.i32) : input_of(g, read_npy(d.file("text_state.npy").u8string()));
            ggml_tensor * speaker_summary = d.reference() ? g.input(summary, (int64_t) summary.size()) : model.tensor("duration.null_speaker");
            ggml_tensor * caption_state = d.caption() ? input_of(g, read_npy(d.file("caption_state.npy").u8string())) : nullptr;
            ggml_tensor * style_state = style && d.has("style_state.npy") ? input_of(g, read_npy(d.file("style_state.npy").u8string())) : nullptr;
            const DurationGraph dg = duration.build(g, text_state, ids.i32, speaker_summary, caption_state, style_state);
            for (ggml_tensor * out : {dg.sum, dg.frames, dg.rates, dg.units}) {
                if (out) g.output(out);
            }
            g.compute(backend, allocr);
            if (d.has("duration_token_frames.npy")) {
                const Diff dt = compare(duration.token_frames(dg), read_npy(d.file("duration_token_frames.npy").u8string()).f32);
                print_diff("  each token's frames", dt);
                // Measured on an Apple M5: as the length below. A token given another's rate or span falls far below.
                ok = ok && dt.snr_db > 20;
            }
            const float predicted = duration.predicted_sum(dg);
            const int frames = duration.length(options, predicted, continuation).frames;
            std::printf("  duration%s%s%s: log(1 + frames) %.6f (official %.6f), scale %g at speed %g, %d frames (official %d)\n",
                        d.reference() ? "" : " with the null speaker", d.caption() ? " with the caption" : "", style_state ? " with the style" : "",
                        std::log1p(predicted), log_frames.f32[0], options.duration_scale, options.speed, frames, want);
            // F32 and F16 give the official frames; Q8_0 weights move a 27 s text by one frame (40 ms).
            ok = ok && std::abs(frames - want) <= 1;
        }
        ggml_gallocr_free(allocr);
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
