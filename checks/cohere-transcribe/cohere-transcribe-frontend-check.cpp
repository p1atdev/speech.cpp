// Checks Cohere Transcribe's cut of long audio and its features against transformers' on each dump of
// reference/cohere-transcribe/dump.py: the chunks' bounds, which must be the feature extractor's exactly, the dither's
// normal draws against torch.randn() of the same seed, and each chunk's features from its samples. The dumps are those
// of the model, in <reference out dir>/<its general.name>/.
//
// usage: cohere-transcribe-frontend-check <model.gguf> <reference out dir>

#include <cstdio>
#include <string>
#include <vector>

#include "args.h"
#include "ggml-cpu.h"
#include "cohere-transcribe/frontend.h"
#include "cohere-transcribe/layout.h"
#include "cohere-transcribe/split.h"
#include "compare.h"
#include "dumps.h"

using namespace cohere_transcribe;

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir>\n", args[0].c_str());
        return 2;
    }
    try {
        bool ok = true;
        // The frontend runs on the host; the backend only holds its window and filterbank.
        ggml_backend_t backend = ggml_backend_cpu_init();
        {
            const ModelFile model(args[1], backend, layout, [](const std::string & name) { return name.rfind("frontend.", 0) == 0; });
            const Frontend frontend(model);
            const Splitter splitter(model);
            for (const auto & dir : cohere_dumps(args[2], model)) {
                const CohereDump d = read_cohere_dump(dir);
                const Npy samples = d.npy("audio");
                const std::vector<int64_t> bounds = splitter.bounds(samples.f32);
                bool same = bounds.size() == d.chunks.size() + 1;
                for (size_t k = 0; same && k < d.chunks.size(); k++) same = bounds[k] == d.chunks[k].begin && bounds[k + 1] == d.chunks[k].end;
                std::printf("%s: %zu chunks, bounds %s\n", dir.filename().u8string().c_str(), d.chunks.size(), same ? "equal" : "DIFFERENT");
                ok = ok && same;
                for (size_t k = 0; k < d.chunks.size(); k++) {
                    const std::vector<float> chunk(samples.f32.begin() + d.chunks[k].begin, samples.f32.begin() + d.chunks[k].end);
                    // The dither's draws, which torch computes in float32 with the C library's logarithm, sine and cosine,
                    // as this does on the same machine; an x86 build of PyTorch with AVX2 vectorizes them.
                    const Npy noise = d.npy("chunk" + std::to_string(k) + ".noise");
                    const Diff drawn = compare(torch_randn(chunk.size(), chunk.size()), noise.f32);
                    print_diff("  chunk " + std::to_string(k) + " dither draws", drawn);
                    ok = ok && noise.f32.size() == chunk.size() && drawn.snr_db > 100;
                    const std::vector<float> got = frontend.features(chunk);
                    const Npy want = d.npy("chunk" + std::to_string(k) + ".features");
                    const Diff diff = compare(got, want.f32);
                    print_diff("  chunk " + std::to_string(k) + " features", diff);
                    // The features of float32 against this double-precision frontend: 60 dB is far below what the dumps give.
                    ok = ok && got.size() == want.f32.size() && diff.snr_db > 60;
                }
            }
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
