#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "alignment.h"
#include "decoder.h"
#include "encoder.h"
#include "frontend.h"
#include "heads.h"
#include "model-file.h"
#include "split.h"
#include "text.h"
#include "words.h"

namespace cohere_transcribe {

/**
 * What a recognition asks of the model besides its audio: the language it forces, or none, the transcript mode, and
 * whether it times the words.
 */
struct RecognitionRequest {
    /** An index of general.languages, or none to let the model detect the language. */
    std::optional<size_t> language;
    /** An index of prompt.mode_names: verbatim keeps fillers and repetitions, clean leaves them out. */
    size_t mode = 0;
    bool timestamps = false;
};

/** A piece of a recognition's text and its times, in seconds from the start of the audio. */
struct TimedText {
    double start = 0, end = 0;
    std::string text;
};

/**
 * What a recognition found: its text, and whether the decoding of a chunk reached the most ids the model writes; for a
 * request with timestamps, the words align_word_timestamps() times with their times, and the tokens and segments, whose
 * texts joined are the text, or why it has none.
 */
struct Recognition {
    std::string text;
    bool limited = false;
    std::vector<TimedText> words, tokens, segments;
    std::string untimed;
};

/**
 * What the recognition of one chunk did, for the checks: its bounds in samples, its feature frames, its prompt, ids and
 * text, and for a request with timestamps its words and their alignment.
 */
struct ChunkReport {
    int64_t begin = 0, end = 0, frames = 0;
    std::vector<int32_t> prompt, ids;
    std::string text;
    bool limited = false;
    std::vector<Word> words;
    ChunkAlignment alignment;
};

/**
 * Cohere Transcribe 2.0 as transformers' processor.apply_transcription_request(), model.generate() and
 * processor.decode() run it: the audio cut into chunks of up to 35 s at quiet points; for each chunk its features,
 * the encoder and the bridge, and greedy decoding after the prompt of the request's mode and language; each chunk's
 * text decoded and the texts joined. With timestamps, the alignment heads run on the encoder's blocks of each chunk, and
 * processor.align_word_timestamps() times the words of each chunk's text. It reads one GGUF file and computes on one
 * backend, a chunk at a time.
 */
class Recognizer {
public:
    Recognizer(const std::string & path, ggml_backend_t backend);

    /**
     * Recognizes mono samples at sample_rate(). `progress` hears how far the work has come, from 0 to 1, of each chunk an
     * equal share, of which the encoder takes a third and the ids written the rest; false stops the work, and what it
     * returns is then not a recognition. `chunks`, when given, gets the report of each chunk.
     */
    Recognition recognize(const std::vector<float> & samples, const RecognitionRequest & request, const std::function<bool(double)> & progress,
                          std::vector<ChunkReport> * chunks = nullptr);

    /** The decoder's prompt of a request. */
    std::vector<int32_t> prompt(const RecognitionRequest & request) const;

    /** What the encoder gives for one chunk. */
    struct Encoding {
        /** The bridged encoder output, [hidden, frames] in ggml order, and its frames. */
        std::vector<float> bridged;
        int64_t frames = 0;
        /** The chunk's feature frames. */
        int64_t feature_frames = 0;
        /** With the heads, their logits: [classes, frames] and [2, feature frames]. */
        std::vector<float> ctc, boundary;
    };

    /** The encoding of a chunk of samples, with the alignment heads' logits where `heads` asks for them. */
    Encoding encode(const std::vector<float> & chunk, bool heads);

    int sample_rate() const { return frontend_.sample_rate(); }
    const std::vector<std::string> & languages() const { return languages_; }
    const std::vector<std::string> & modes() const { return modes_; }

    const ModelFile & model() const { return model_; }
    const Frontend & frontend() const { return frontend_; }
    const Encoder & encoder() const { return encoder_; }
    Decoder & decoder() { return decoder_; }
    const Text & text() const { return text_; }
    const AlignmentHeads & heads() const { return heads_; }
    const Words & words() const { return words_; }
    const Aligner & aligner() const { return aligner_; }
    const Splitter & splitter() const { return splitter_; }
    ggml_backend_t backend() const { return backend_; }

private:
    /**
     * The tokens and segments of `out`'s text from the words of each chunk and their times, or why it has none. `starts`
     * gives the byte of the text at which each chunk's text starts.
     */
    void time(Recognition & out, const std::vector<size_t> & starts, const std::vector<ChunkReport> & chunks) const;

    ModelFile model_;
    ggml_backend_t backend_;
    Frontend frontend_;
    Encoder encoder_;
    Decoder decoder_;
    Text text_;
    Splitter splitter_;
    AlignmentHeads heads_;
    Words words_;
    Aligner aligner_;
    std::vector<std::string> languages_, modes_, separators_, breaks_;
    std::vector<int32_t> prefix_, mode_ids_, language_ids_;
    int32_t auto_language_;
};

}  // namespace cohere_transcribe
