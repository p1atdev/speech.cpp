// Checks Cohere Transcribe's decoder, text and whole recognition against transformers' on each dump of
// reference/cohere-transcribe/dump.py. For each chunk, from the dump's own bridged encoder output: the prompt the
// request makes, the logits of each id the dump wrote, teacher-forced, and the ids greedy decoding writes and their
// text, which must be the dump's. Then the whole recognition from the audio, whose text must be the dump's. The dumps
// are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: cohere-transcribe-decoder-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "cohere-transcribe/layout.h"
#include "cohere-transcribe/recognizer.h"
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
            Recognizer recognizer(args[1], backend);
            const ModelFile & model = recognizer.model();
            const bool exact = model.tensor("dec.blk.0.attn_q")->type == GGML_TYPE_F32 && ggml_backend_is_cpu(backend);
            const double threshold_db = exact ? 50 : 20;
            std::printf("logits threshold: %.0f dB; ids and texts %s\n", threshold_db, exact ? "must equal the dumps'" : "are reported");
            for (const auto & dir : cohere_dumps(args[2], model)) {
                const CohereDump d = read_cohere_dump(dir);
                std::printf("%s\n", dir.filename().u8string().c_str());
                RecognitionRequest request;
                const auto & languages = recognizer.languages();
                if (d.language) request.language = (size_t) (std::find(languages.begin(), languages.end(), *d.language) - languages.begin());
                request.mode = (size_t) (std::find(recognizer.modes().begin(), recognizer.modes().end(), d.transcript_mode) - recognizer.modes().begin());
                const std::vector<int32_t> prompt = recognizer.prompt(request);
                std::vector<std::string> texts;
                for (size_t k = 0; k < d.chunks.size(); k++) {
                    const std::string c = "chunk" + std::to_string(k);
                    if (prompt != d.chunks[k].prompt) {
                        std::printf("  %s: the prompt differs from the dump's\n", c.c_str());
                        ok = false;
                        continue;
                    }
                    const Npy bridged = d.npy(c + ".bridged"), ids = d.npy(c + ".ids"), logits = d.npy(c + ".logits");
                    const int64_t frames = bridged.shape[0];
                    const std::vector<int32_t> written(ids.i32.begin() + (std::ptrdiff_t) prompt.size(), ids.i32.end());
                    std::vector<float> got;
                    recognizer.decoder().generate(bridged.f32, frames, prompt, [](size_t) { return true; }, &written, &got);
                    Diff worst = compare(got, logits.f32);
                    size_t agree = 0;
                    const size_t vocab = (size_t) recognizer.decoder().vocab();
                    for (size_t s = 0; s < written.size() && (s + 1) * vocab <= got.size(); s++) {
                        const auto row = got.begin() + (std::ptrdiff_t) (s * vocab);
                        agree += (size_t) (std::max_element(row, row + (std::ptrdiff_t) vocab) - row) == (size_t) written[s];
                    }
                    print_diff("  " + c + " teacher-forced logits", worst);
                    std::printf("  %s argmax agrees at %zu of %zu steps\n", c.c_str(), agree, written.size());
                    const Generation gen = recognizer.decoder().generate(bridged.f32, frames, prompt, [](size_t) { return true; });
                    const std::string text = recognizer.text().decode(gen.ids);
                    const bool same = gen.ids == written && text == d.chunks[k].text;
                    std::printf("  %s greedy: %zu ids, %s\n", c.c_str(), gen.ids.size(), same ? "ids and text equal to the dump's" : "DIFFERENT");
                    if (!same) std::printf("    got:  %s\n    want: %s\n", text.c_str(), d.chunks[k].text.c_str());
                    ok = ok && got.size() == logits.f32.size() && worst.snr_db > threshold_db && (!exact || same);
                    texts.push_back(text);
                }
                const std::string joined = recognizer.text().join(texts, d.language);
                std::printf("  joined text %s\n", joined == d.text ? "equal to the dump's" : "DIFFERENT");
                ok = ok && (!exact || joined == d.text);
                const Recognition whole = recognizer.recognize(d.npy("audio").f32, request, [](double) { return true; });
                std::printf("  recognize(): %s\n", whole.text == d.text ? "equal to the dump's" : ("DIFFERENT: " + whole.text).c_str());
                ok = ok && (!exact || whole.text == d.text);
            }
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
