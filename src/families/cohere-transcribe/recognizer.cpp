#include "recognizer.h"

#include <cctype>
#include <memory>
#include <utility>

#include "error.h"
#include "layout.h"
#include "log.h"
#include "python-round.h"
#include "sentence-segments.h"

namespace cohere_transcribe {

Recognizer::Recognizer(const std::string & path, ggml_backend_t backend)
    : model_(path, backend, layout),
      backend_(backend),
      frontend_(model_),
      encoder_(model_),
      decoder_(model_, backend),
      text_(model_),
      splitter_(model_),
      heads_(model_),
      words_(model_),
      aligner_(model_, words_.blank()),
      languages_(model_.str_array("general.languages")),
      modes_(model_.str_array("cohere-transcribe.prompt.mode_names")),
      separators_(model_.str_array("cohere-transcribe.segment.separators")),
      breaks_(model_.str_array("cohere-transcribe.segment.breaks")),
      prefix_(model_.i32_array("cohere-transcribe.prompt.prefix_ids")),
      mode_ids_(model_.i32_array("cohere-transcribe.prompt.mode_ids")),
      language_ids_(model_.i32_array("cohere-transcribe.prompt.language_ids")),
      auto_language_(model_.i32("cohere-transcribe.prompt.auto_language_id")) {}

std::vector<int32_t> Recognizer::prompt(const RecognitionRequest & request) const {
    // The chat template's '<|startofcontext|><|startoftranscript|><|pnc|>', the mode's token and the language's, after
    // the decoder start token.
    std::vector<int32_t> ids = prefix_;
    ids.push_back(mode_ids_.at(request.mode));
    ids.push_back(request.language ? language_ids_.at(*request.language) : auto_language_);
    return ids;
}

Recognizer::Encoding Recognizer::encode(const std::vector<float> & chunk, bool heads) {
    Encoding out;
    const std::vector<float> features = frontend_.features(chunk);
    out.feature_frames = (int64_t) features.size() / frontend_.mels();
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)),
                                                                          ggml_gallocr_free);
    if (!allocator) throw Error(Fault::OutOfMemory, "cannot create the encoder's allocator");
    Graph g;
    EncoderStages stages;
    ggml_tensor * bridged = encoder_.build(g, features, out.feature_frames, heads ? &stages : nullptr);
    g.output(bridged);
    HeadLogits logits;
    if (heads) {
        logits = heads_.build(g, stages.layers.at((size_t) heads_.timestamp_layer()), stages.layers.at((size_t) heads_.boundary_layer()), features,
                              out.feature_frames);
        g.output(logits.ctc);
        g.output(logits.boundary);
    }
    g.compute(backend_, allocator.get());
    out.frames = bridged->ne[1];
    out.bridged = Graph::read(bridged);
    if (heads) {
        out.ctc = Graph::read(logits.ctc);
        out.boundary = Graph::read(logits.boundary);
    }
    return out;
}

Recognition Recognizer::recognize(const std::vector<float> & samples, const RecognitionRequest & request,
                                  const std::function<bool(double)> & progress, std::vector<ChunkReport> * chunks) {
    const std::vector<int64_t> bounds = splitter_.bounds(samples);
    const size_t n = bounds.size() - 1;
    const std::vector<int32_t> ids = prompt(request);
    const std::optional<std::string> language = request.language ? std::optional<std::string>(languages_[*request.language]) : std::nullopt;
    const double steps = (double) decoder_.max_new_tokens(ids.size());
    std::vector<std::string> texts;
    std::vector<ChunkReport> reports;
    Recognition out;
    for (size_t k = 0; k < n; k++) {
        const std::vector<float> chunk(samples.begin() + (std::ptrdiff_t) bounds[k], samples.begin() + (std::ptrdiff_t) bounds[k + 1]);
        const Encoding encoding = encode(chunk, request.timestamps);
        if (!progress((k + 1.0 / 3) / n)) return {};
        bool stopped = false;
        const Generation gen = decoder_.generate(encoding.bridged, encoding.frames, ids, [&](size_t written) {
            stopped = !progress((k + 1.0 / 3 + 2.0 / 3 * (double) written / steps) / n);
            return !stopped;
        });
        if (stopped) return {};
        texts.push_back(text_.decode(gen.ids));
        out.limited = out.limited || gen.limited;
        ChunkReport report{bounds[k], bounds[k + 1], encoding.feature_frames, ids, gen.ids, texts.back(), gen.limited, {}, {}};
        if (request.timestamps) {
            report.words = words_.split(texts.back(), text_.unspaced(texts.back(), language));
            report.alignment = aligner_.align(report.words, encoding.ctc, encoding.boundary, encoding.feature_frames);
        }
        reports.push_back(std::move(report));
    }
    std::vector<size_t> starts;
    out.text = text_.join(texts, language, &starts);
    if (request.timestamps) time(out, starts, reports);
    if (chunks) *chunks = std::move(reports);
    return out;
}

void Recognizer::time(Recognition & out, const std::vector<size_t> & starts, const std::vector<ChunkReport> & chunks) const {
    // align_word_timestamps()' words: each chunk's times shifted by the durations of the chunks before it, and rounded.
    std::vector<size_t> begins_of_words;
    double offset = 0;
    for (size_t k = 0; k < chunks.size(); k++) {
        const ChunkAlignment & a = chunks[k].alignment;
        if (a.untimed) {
            out.words.clear();
            out.untimed = *a.error;
            return;
        }
        if (a.error) log_message(LogLevel::Warn, "Cohere Transcribe: " + *a.error);
        for (const WordTime & t : a.timed) {
            const Word & w = chunks[k].words[t.word];
            out.words.push_back({python_round(offset + t.start, 2), python_round(offset + t.end, 2), w.text});
            begins_of_words.push_back(starts[k] + w.begin);
        }
        offset += aligner_.duration(chunks[k].frames);
    }
    if (out.words.empty()) {
        if (!out.text.empty()) out.untimed = "the text holds no word to time";
        return;
    }
    // A token runs from a timed word, with the spaces before it, to the next one: the characters without a time, such as
    // punctuation, join the word before them. Words that start at the same character are one token.
    std::vector<size_t> begins;
    for (size_t i = 0; i < out.words.size(); i++) {
        const TimedText & w = out.words[i];
        size_t begin = begins_of_words[i];
        while (begin > 0 && std::isspace((unsigned char) out.text[begin - 1])) begin--;
        if (begins.empty()) begin = 0;
        if (!begins.empty() && begin <= begins.back()) {
            out.tokens.back().end = w.end;
            continue;
        }
        begins.push_back(begin);
        out.tokens.push_back({w.start, w.end, ""});
    }
    std::vector<std::string> texts;
    for (size_t i = 0; i < begins.size(); i++) {
        const size_t end = i + 1 < begins.size() ? begins[i + 1] : out.text.size();
        out.tokens[i].text = out.text.substr(begins[i], end - begins[i]);
        texts.push_back(out.tokens[i].text);
    }
    size_t first = 0;
    for (size_t end : segment_ends(texts, std::vector<bool>(texts.size(), true), separators_, breaks_)) {
        TimedText s{out.tokens[first].start, out.tokens[end - 1].end, ""};
        for (size_t k = first; k < end; k++) s.text += texts[k];
        out.segments.push_back(std::move(s));
        first = end;
    }
}

}  // namespace cohere_transcribe
