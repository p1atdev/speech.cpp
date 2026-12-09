#include "sentences.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>

#include "unicode.h"

namespace {

/**
 * A model whose request speaks less than this, in seconds, speaks a text a sentence at a time: Irodori-TTS speaks 30 s,
 * which a few sentences pass, and Qwen3-TTS 655 s, which a paragraph does not.
 */
constexpr double kShortRequest = 60;

/**
 * The silence a join after a sentence holds at least, in seconds. Two Irodori-TTS sentences spoken alone and joined
 * leave 0.15 s between them in the voice none and 0.6 to 0.67 s in a voice of a reference, which carries the
 * reference's own silences, where one request of six sentences pauses 1.04 to 1.12 s and 0.79 to 0.85 s between them
 * (both v4.1 models, seeds 1 to 3, silence at or under kSilent, Apple M5, 2026-10-08). A fixed pause would leave one
 * of the voices 0.7 s off, so the join is topped up to a pause between the two.
 */
constexpr double kSentencePause = 0.9;

/** The largest magnitude of a sample counted as silence, -40 dBFS. */
constexpr float kSilent = 0.01f;

/** The first characters of `text` for a message, with an ellipsis where it goes on. */
std::string excerpt(const std::string & text) {
    size_t at = 0;
    for (int i = 0; i < 24 && at < text.size(); i++) at += utf8_code_point(text, at).second;
    return at < text.size() ? text.substr(0, at) + "…" : text;
}

/**
 * Passes the audio of the requests on, and gives the join after a sentence at least kSentencePause of silence: the
 * silence after the last sound passed on, and the silence a request begins with, which it holds back until the
 * request's first sound comes, topped up with zeros.
 */
class Joiner {
public:
    Joiner(speech_audio_callback out, void * user_data, int rate)
        : out_(out), user_data_(user_data), pause_((size_t) std::lround(kSentencePause * rate)) {}

    /** The audio callback of every request, with the joiner as its user data. */
    static int receive(const float * s, size_t n, void * self) { return static_cast<Joiner *>(self)->take(s, n); }

    /** Begins a request, whose audio received() then counts. */
    void begin() { received_ = 0; }
    /** Says that a sentence ended, so that the next sound comes after its pause. */
    void sentence_ended() { pausing_ = true; }
    /** Passes on the silence that a request ended in while it was held back; nonzero when the callback stops. */
    int finish() {
        if (held_.empty()) return 0;
        trailing_ += held_.size();
        const int stop = pass(held_.data(), held_.size());
        held_.clear();
        return stop;
    }
    uint64_t received() const { return received_; }
    uint64_t passed() const { return passed_; }

private:
    int take(const float * s, size_t n) {
        received_ += n;
        if (pausing_) {
            size_t first = 0;
            while (first < n && std::fabs(s[first]) <= kSilent) first++;
            if (first == n) {
                held_.insert(held_.end(), s, s + n);
                return 0;
            }
            pausing_ = false;
            const size_t silent = trailing_ + held_.size() + first;
            if (silent < pause_) {
                const std::vector<float> zeros(pause_ - silent, 0.0f);
                if (const int stop = pass(zeros.data(), zeros.size())) return stop;
            }
            if (const int stop = finish()) return stop;
        }
        size_t last = n;
        while (last > 0 && std::fabs(s[last - 1]) <= kSilent) last--;
        trailing_ = last == 0 ? trailing_ + n : n - last;
        return pass(s, n);
    }

    int pass(const float * s, size_t n) {
        passed_ += n;
        return out_(s, n, user_data_);
    }

    speech_audio_callback out_;
    void * user_data_;
    size_t pause_;
    bool pausing_ = false;
    std::vector<float> held_;
    uint64_t trailing_ = 0, received_ = 0, passed_ = 0;
};

/** A cut finer than `cut`, or none after the spaces. */
std::optional<Cut> finer(Cut cut) {
    if (cut == Cut::Sentences) return Cut::Clauses;
    if (cut == Cut::Clauses) return Cut::Words;
    return std::nullopt;
}

/**
 * The library refuses a text too long for one request, in its tokens or in its predicted speech, as out_of_range naming
 * the text, before the request passes any audio.
 */
bool too_long(const Failure & e) {
    return e.code() == speech_status_name(SPEECH_ERROR_OUT_OF_RANGE) && e.option() == "text";
}

/** One synthesis of a text, request after request. */
class Speaker {
public:
    Speaker(speech_model * model, const speech_model_info * info, const std::vector<RequestOption> & options, Split split,
            speech_audio_callback on_audio, speech_progress_callback on_progress, void * user_data, Cancellation & cancellation,
            const Preceding * preceding)
        : model_(model),
          preceding_(preceding),
          options_(options),
          split_(split),
          on_progress_(on_progress),
          user_data_(user_data),
          cancellation_(cancellation),
          joiner_(on_audio, user_data, speech_model_info_sample_rate(info)),
          by_sentence_(speaks_by_sentence(info)),
          draws_seed_(speech_model_info_takes(info, SPEECH_OPT_SEED) &&
                      std::none_of(options.begin(), options.end(), [](const RequestOption & o) { return o.option == SPEECH_OPT_SEED; })) {}

    std::optional<Spoken> speak_text(const std::string & text) {
        const bool sentence_each = by_sentence_ && split_ == Split::Sentences;
        const std::vector<std::string> sentences = sentence_each ? cut_text(text, Cut::Sentences) : std::vector<std::string>();
        if (sentences.size() > 1) {
            for (size_t i = 0; i < sentences.size(); i++) {
                if (i > 0) joiner_.sentence_ended();
                if (!speak(sentences[i], Cut::Clauses)) break;
            }
        } else {
            speak(text, !by_sentence_ ? std::nullopt : std::optional<Cut>(sentence_each ? Cut::Clauses : Cut::Sentences));
        }
        if (cancelled_) return std::nullopt;
        spoken_.samples = joiner_.passed();
        return spoken_;
    }

private:
    /**
     * Speaks `text` as one request, or, where the library refuses it as too long and a cut is left, its pieces at that
     * cut; false once the synthesis has ended, cancelled or stopped.
     */
    bool speak(const std::string & text, std::optional<Cut> cut) {
        const Request request = new_request(model_);
        speech_request * r = request.get();
        joiner_.begin();
        speech_status status = SPEECH_OK;
        try {
            check(speech_request_set_text(r, text.c_str()));
            if (preceding_ && spoken_.requests == 0) {
                check(speech_request_set_audio(r, preceding_->samples.data(), preceding_->samples.size(), preceding_->sample_rate));
            }
            apply_options(r, options_);
            if (on_progress_) check(speech_request_set_progress(r, on_progress_, user_data_));
            status = check(cancellation_.run(r, [&] { return speech_synthesize(r, Joiner::receive, &joiner_); }));
        } catch (const Failure & e) {
            if (!cut || !too_long(e) || joiner_.received() > 0) throw;
            return speak_pieces(text, *cut, e);
        }
        if (status == SPEECH_CANCELLED || joiner_.finish() != 0) {
            cancelled_ = true;
            return false;
        }
        const speech_result * result = speech_request_result(r);
        if (spoken_.requests++ == 0) {
            spoken_.seed = speech_result_seed(result);
            if (draws_seed_) options_.push_back({SPEECH_OPT_SEED, spoken_.seed});
        }
        spoken_.stop = speech_result_stop(result);
        return spoken_.stop == SPEECH_STOP_COMPLETE;
    }

    /**
     * Speaks the pieces of a text the library refused, cut at `cut` or, where that leaves it whole, finer; sentences
     * cut apart are joined with a sentence's pause, as a text spoken a sentence at a time.
     */
    bool speak_pieces(const std::string & text, Cut cut, const Failure & refused) {
        for (std::optional<Cut> at = cut; at; at = finer(*at)) {
            const std::vector<std::string> pieces = cut_text(text, *at);
            if (pieces.size() < 2) continue;
            for (size_t i = 0; i < pieces.size(); i++) {
                if (i > 0 && *at == Cut::Sentences) joiner_.sentence_ended();
                if (!speak(pieces[i], finer(*at))) return false;
            }
            return true;
        }
        throw Failure(refused.code(), refused.option(),
                      "\"" + excerpt(text) + "\" has no comma or space to cut it at, and is too long for one request: " + refused.what());
    }

    speech_model * model_;
    const Preceding * preceding_;
    std::vector<RequestOption> options_;
    Split split_;
    speech_progress_callback on_progress_;
    void * user_data_;
    Cancellation & cancellation_;
    Joiner joiner_;
    bool by_sentence_, draws_seed_;
    bool cancelled_ = false;
    Spoken spoken_;
};

}  // namespace

double longest_request_seconds(const speech_model_info * info) {
    double longest = INFINITY;
    for (const speech_option o : {SPEECH_OPT_SECONDS, SPEECH_OPT_MAX_SECONDS}) {
        if (!speech_model_info_takes(info, o)) continue;
        double minimum = 0, maximum = 0;
        int exclusive = 0;
        check(speech_model_info_option_range(info, o, &minimum, &maximum, &exclusive));
        longest = std::min(longest, maximum);
    }
    return longest;
}

bool speaks_by_sentence(const speech_model_info * info) {
    return longest_request_seconds(info) < kShortRequest;
}

std::optional<Spoken> speak_text(speech_model * model, const std::string & text, const std::vector<RequestOption> & options, Split split,
                                 speech_audio_callback on_audio, speech_progress_callback on_progress, void * user_data,
                                 Cancellation & cancellation, const Preceding * preceding) {
    const ModelInfo info = model_info(model);
    return Speaker(model, info.get(), options, split, on_audio, on_progress, user_data, cancellation, preceding).speak_text(text);
}
