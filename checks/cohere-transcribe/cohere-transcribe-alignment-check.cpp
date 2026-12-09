// Checks Cohere Transcribe's word times against transformers' and torchaudio's on each chunk of each dump of
// reference/cohere-transcribe/dump.py, each stage from the dump's own inputs: the CTC head's and the word boundary head's
// logits from the encoder blocks they read and the features; then, from the dump's logits, the words of the chunk's text
// with their labels, the path of forced_align(), the label spans and each word's times from the CTC head and with the
// boundary head, which must be the dump's exactly. Then the whole recognition with timestamps from the audio: its words
// and their times against align_word_timestamps()' result, and its tokens and segments, whose texts must join into the
// text. The dumps are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: cohere-transcribe-alignment-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cmath>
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

namespace {

double number(const JsonValue & v) {
    return std::stod(v.text);
}

/** The times of `words` against the dump's [[word, start, end]]: whether the words are the same, and how many times differ. */
struct TimesDiff {
    bool same_words = true;
    size_t differ = 0;
    double largest = 0;
};

TimesDiff compare_times(const std::vector<std::string> & texts, const std::vector<std::pair<double, double>> & times, const JsonValue & want) {
    TimesDiff d;
    d.same_words = texts.size() == want.items.size();
    for (size_t i = 0; d.same_words && i < texts.size(); i++) {
        const JsonValue & w = want.items[i];
        d.same_words = texts[i] == w.items[0].text;
        const double ds = std::fabs(times[i].first - number(w.items[1])), de = std::fabs(times[i].second - number(w.items[2]));
        d.differ += (ds != 0) + (de != 0);
        d.largest = std::max({d.largest, ds, de});
    }
    return d;
}

}  // namespace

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
            const ggml_type type = model.tensor("align.ctc.weight")->type;
            const bool exact = model.tensor("enc.blk.0.attn_q.weight")->type == GGML_TYPE_F32 && ggml_backend_is_cpu(backend);
            // The heads on the dumps' blocks land 109.8 dB or more from transformers' on the CPU in F32, 62.2 dB or more
            // with F16 weights on the CPU and on Metal, and the CTC head of Q8_0 41.8 dB or more, on both models' dumps
            // (2026-12-08). On Metal, one word of the nano model's ja-auto dump ends a CTC frame (0.08 s) away from the
            // official time.
            const double threshold_db = exact ? 90 : type == GGML_TYPE_Q8_0 ? 35 : 55;
            std::printf("heads' logits threshold: %.0f dB; the whole recognition's text and times %s\n", threshold_db,
                        exact ? "must equal the dumps'" : "are reported");
            const AlignmentHeads & heads = recognizer.heads();
            const int64_t d_model = recognizer.encoder().d_model();
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & dir : cohere_dumps(args[2], model)) {
                const CohereDump d = read_cohere_dump(dir);
                std::printf("%s\n", dir.filename().u8string().c_str());
                const JsonValue meta = read_cohere_meta(dir);
                for (size_t k = 0; k < d.chunks.size(); k++) {
                    const std::string c = "chunk" + std::to_string(k);
                    const Npy features = d.npy(c + ".features"), ctc = d.npy(c + ".ctc_logits"), boundary = d.npy(c + ".boundary_logits");
                    const int64_t frames = features.shape[0];
                    {
                        Graph g;
                        ggml_tensor * ctc_layer = g.input(d.npy(c + ".layer" + std::to_string(heads.timestamp_layer())).f32, d_model, d.chunks[k].encoded_frames);
                        ggml_tensor * boundary_layer = g.input(d.npy(c + ".layer" + std::to_string(heads.boundary_layer())).f32, d_model, d.chunks[k].encoded_frames);
                        const HeadLogits logits = heads.build(g, ctc_layer, boundary_layer, features.f32, frames);
                        g.output(logits.ctc);
                        g.output(logits.boundary);
                        g.compute(backend, allocr);
                        const Diff ctc_diff = compare(Graph::read(logits.ctc), ctc.f32), boundary_diff = compare(Graph::read(logits.boundary), boundary.f32);
                        print_diff("  " + c + " CTC logits", ctc_diff);
                        print_diff("  " + c + " boundary logits", boundary_diff);
                        ok = ok && Graph::read(logits.ctc).size() == ctc.f32.size() && Graph::read(logits.boundary).size() == boundary.f32.size() &&
                             ctc_diff.snr_db > threshold_db && boundary_diff.snr_db > threshold_db;
                    }

                    const JsonValue & want = *meta.member("chunks")->items[k].member("alignment");
                    const std::string & text = d.chunks[k].text;
                    const std::vector<Word> words = recognizer.words().split(text, recognizer.text().unspaced(text, d.language));
                    bool same_words = words.size() == want.member("words")->items.size();
                    for (size_t i = 0; same_words && i < words.size(); i++) {
                        const JsonValue & w = want.member("words")->items[i];
                        std::vector<int32_t> labels;
                        for (const JsonValue & l : w.items[1].items) labels.push_back(std::stoi(l.text));
                        same_words = words[i].text == w.items[0].text && words[i].labels == labels;
                    }
                    const ChunkAlignment a = recognizer.aligner().align(words, ctc.f32, boundary.f32, frames);
                    const JsonValue * split = want.member("split");
                    const bool want_error = want.member("error")->kind == JsonValue::Kind::String;
                    const int want_split = split->kind == JsonValue::Kind::Number ? std::stoi(split->text) : 0;
                    bool same = same_words && a.split == want_split && a.untimed == (want_split == 0 && want_error) && a.error.has_value() == want_error;
                    std::vector<int32_t> path;
                    for (const JsonValue & v : want.member("path")->items) path.push_back(std::stoi(v.text));
                    std::vector<std::pair<int64_t, int64_t>> spans;
                    for (const JsonValue & v : want.member("spans")->items) spans.push_back({std::stoll(v.items[0].text), std::stoll(v.items[1].text)});
                    const bool same_path = a.path == path, same_spans = a.spans == spans;
                    std::vector<std::string> ctc_words, timed_words;
                    std::vector<std::pair<double, double>> ctc_times, timed_times;
                    for (const WordTime & t : a.ctc) {
                        ctc_words.push_back(words[t.word].text);
                        ctc_times.push_back({t.start, t.end});
                    }
                    for (const WordTime & t : a.timed) {
                        timed_words.push_back(words[t.word].text);
                        timed_times.push_back({t.start, t.end});
                    }
                    const TimesDiff ctc_diff = compare_times(ctc_words, ctc_times, *want.member("ctc"));
                    const TimesDiff timed_diff = compare_times(timed_words, timed_times, *want.member("timed"));
                    same = same && same_path && same_spans && ctc_diff.same_words && ctc_diff.differ == 0 && timed_diff.same_words && timed_diff.differ == 0;
                    std::printf("  %s alignment of %zu words, split %d: %s\n", c.c_str(), words.size(), a.split,
                                same ? "words, path, spans and times equal to the dump's" : "DIFFERENT");
                    if (!same) {
                        std::printf("    words %s, path %s, spans %s, CTC times %zu differ, times %zu differ, error %s\n", same_words ? "equal" : "DIFFERENT",
                                    same_path ? "equal" : "DIFFERENT", same_spans ? "equal" : "DIFFERENT", ctc_diff.differ, timed_diff.differ,
                                    a.error ? a.error->c_str() : "none");
                    }
                    ok = ok && same;
                }

                RecognitionRequest request;
                const auto & languages = recognizer.languages();
                if (d.language) request.language = (size_t) (std::find(languages.begin(), languages.end(), *d.language) - languages.begin());
                request.mode = (size_t) (std::find(recognizer.modes().begin(), recognizer.modes().end(), d.transcript_mode) - recognizer.modes().begin());
                request.timestamps = true;
                const Recognition whole = recognizer.recognize(d.npy("audio").f32, request, [](double) { return true; });
                std::vector<std::string> texts;
                std::vector<std::pair<double, double>> times;
                for (const TimedText & w : whole.words) {
                    texts.push_back(w.text);
                    times.push_back({w.start, w.end});
                }
                const TimesDiff diff = compare_times(texts, times, *meta.member("timestamps")->member("words"));
                std::string tokens, segments;
                for (const TimedText & t : whole.tokens) tokens += t.text;
                for (const TimedText & s : whole.segments) segments += s.text;
                const bool joined = whole.untimed.empty() ? tokens == whole.text && segments == whole.text : whole.tokens.empty() && whole.segments.empty();
                std::printf("  recognize(): %zu words%s, %zu of their times differ, by %.2f s at most; %zu tokens and %zu segments %s\n", whole.words.size(),
                            diff.same_words ? " equal to the dump's" : ", DIFFERENT from the dump's", diff.differ, diff.largest, whole.tokens.size(),
                            whole.segments.size(), joined ? "that join into the text" : "that do NOT join into the text");
                if (!whole.untimed.empty()) std::printf("    untimed: %s\n", whole.untimed.c_str());
                if (whole.text != d.text) std::printf("    the text differs from the dump's\n");
                ok = ok && joined && (!exact || (whole.text == d.text && diff.same_words && diff.differ == 0));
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
