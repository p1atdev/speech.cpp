// Checks Cohere Transcribe's encoder and bridge against transformers' on each chunk of each dump of
// reference/cohere-transcribe/dump.py, from the chunk's own features, so that the encoder's error is its own: the
// subsampling, the layers the dump holds, the final norm and the bridge. The dumps are those of the model, in
// <reference out dir>/<its general.name>/.
//
// usage: cohere-transcribe-encoder-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <cstdio>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "cohere-transcribe/encoder.h"
#include "cohere-transcribe/layout.h"
#include "compare.h"
#include "dumps.h"
#include "ggml-cpu.h"
#include "weight-types.h"

using namespace cohere_transcribe;

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16", "Q8_0"}, "its thresholds are those measured with them")) return 2;
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            const ModelFile model(args[1], backend, layout, [](const std::string & name) { return name.rfind("dec.", 0) != 0; });
            const Encoder encoder(model);
            const ggml_type type = model.tensor("enc.blk.0.attn_q.weight")->type;
            // A few frames amplify any rounding of the activations. transformers' own encoder, with the inputs of its
            // linear layers rounded to half precision as the GPUs stage them, puts the 2B model's bridge output on the
            // ja-auto dump 19.9 dB from its float32 output, 98% of the error in 2 of its 309 frames; with the weights and
            // inputs of its linear layers and pointwise convolutions rounded as Q8_0 rounds them, it puts the 2B model's
            // on the 36 frames of ja-long's last chunk 5.2 dB from it, and on the other chunks 8.9 to 30.1 dB (CPU,
            // 2026-12-08).
            const double threshold_db = type == GGML_TYPE_F32 && ggml_backend_is_cpu(backend) ? 60 : type == GGML_TYPE_Q8_0 ? 3 : 15;
            std::printf("bridge output threshold: %.0f dB\n", threshold_db);
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & dir : cohere_dumps(args[2], model)) {
                const CohereDump d = read_cohere_dump(dir);
                std::printf("%s\n", dir.filename().u8string().c_str());
                for (size_t k = 0; k < d.chunks.size(); k++) {
                    const std::string c = "chunk" + std::to_string(k);
                    const Npy features = d.npy(c + ".features");
                    const int64_t frames = features.shape[0];
                    Graph g;
                    EncoderStages stages;
                    ggml_tensor * out = encoder.build(g, features.f32, frames, &stages);
                    g.output(out);
                    g.output(stages.subsampled);
                    g.output(stages.encoded);
                    for (int l : d.layers) g.output(stages.layers[(size_t) l]);
                    g.compute(backend, allocr);
                    const bool same_frames = out->ne[1] == d.chunks[k].encoded_frames && encoder.subsampled_frames(frames) == out->ne[1];
                    if (!same_frames) {
                        std::printf("  %s: %lld encoder frames, not the dump's %lld\n", c.c_str(), (long long) out->ne[1],
                                    (long long) d.chunks[k].encoded_frames);
                        ok = false;
                        continue;
                    }
                    print_diff("  " + c + " subsampled", compare(Graph::read(stages.subsampled), d.npy(c + ".subsampled").f32));
                    for (int l : d.layers) {
                        print_diff("  " + c + " layer " + std::to_string(l),
                                   compare(Graph::read(stages.layers[(size_t) l]), d.npy(c + ".layer" + std::to_string(l)).f32));
                    }
                    print_diff("  " + c + " encoded", compare(Graph::read(stages.encoded), d.npy(c + ".encoded").f32));
                    const Diff bridged = compare(Graph::read(out), d.npy(c + ".bridged").f32);
                    print_diff("  " + c + " bridged", bridged);
                    ok = ok && bridged.snr_db > threshold_db;
                }
            }
            ggml_gallocr_free(allocr);
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
