#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cohere-transcribe/recognizer.h"
#include "engine.h"
#include "language.h"

namespace {

class CohereTranscribeEngine : public Engine {
public:
    CohereTranscribeEngine(const std::string & path, ggml_backend_t backend) : recognizer_(path, backend) {}

    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        cohere_transcribe::RecognitionRequest request;
        request.language = forced_language(values.string(SPEECH_OPT_LANGUAGE));
        const std::vector<std::string> & modes = recognizer_.modes();
        const std::string mode = values.string(SPEECH_OPT_TRANSCRIPT_MODE);
        request.mode = (size_t) (std::find(modes.begin(), modes.end(), mode) - modes.begin());
        if (request.mode == modes.size()) throw std::logic_error("the transcript mode " + mode + " passed the C API's check without naming a mode of the model");
        request.timestamps = values.boolean(SPEECH_OPT_TIMESTAMPS);
        const cohere_transcribe::Recognition found = recognizer_.recognize(samples, request, [&](double done) { return run.progress(done); });
        if (run.stopped()) return {};
        run.progress(1);
        Recognized out;
        out.text = found.text;
        for (const cohere_transcribe::TimedText & t : found.tokens) out.tokens.push_back({t.start, t.end, t.text});
        for (const cohere_transcribe::TimedText & t : found.segments) out.segments.push_back({t.start, t.end, t.text});
        if (!found.untimed.empty()) out.untimed = found.untimed;
        out.stop = found.limited ? SPEECH_STOP_MODEL_LIMIT : SPEECH_STOP_COMPLETE;
        // The model writes no language of its own: a forced language is the result's, and auto leaves it without one.
        if (request.language) out.languages.push_back(recognizer_.languages()[*request.language]);
        return out;
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds.
        recognizer_.recognize(std::vector<float>((size_t) recognizer_.sample_rate(), 0.0f), {}, [](double) { return true; });
    }

private:
    /** The model's language that a request's tag names, which the C API has checked, or none for auto. */
    std::optional<size_t> forced_language(const std::string & tag) const {
        if (language_is_auto(tag)) return std::nullopt;
        const std::vector<std::string> & languages = recognizer_.languages();
        for (size_t i = 0; i < languages.size(); i++) {
            if (bcp47_matches(tag, languages[i])) return i;
        }
        throw std::logic_error("the language " + tag + " passed the C API's check without naming a language of the model");
    }

    cohere_transcribe::Recognizer recognizer_;
};

}  // namespace

/**
 * The table of the options Cohere Transcribe 2.0 takes, as transformers' apply_transcription_request() takes them: the
 * language, forced into the decoder's prompt or auto, with which the model detects it and writes no language of its
 * own; timestamps, the times of words that processor.align_word_timestamps() gives, off by default; and the transcript
 * mode, the prompt's style of text, verbatim by default as the processor's.
 */
FamilyInfo describe_cohere_transcribe(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    const std::vector<std::string> modes = file->str_array("cohere-transcribe.prompt.mode_names");
    OptionSpec mode{SPEECH_OPT_TRANSCRIPT_MODE, false, true, modes.front()};
    mode.choices = modes;
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, true, std::string("auto")},
        {SPEECH_OPT_TIMESTAMPS, false, true, false},
        mode,
    };
    return info;
}

std::unique_ptr<Engine> load_cohere_transcribe(const std::string & path, ggml_backend_t backend, int) {
    return std::make_unique<CohereTranscribeEngine>(path, backend);
}
