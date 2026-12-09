#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model-file.h"
#include "words.h"

namespace cohere_transcribe {

/** A word of a chunk timed, by its index among the chunk's words, in seconds from the chunk's start. */
struct WordTime {
    size_t word = 0;
    double start = 0, end = 0;
};

/** The alignment of one chunk's words, with what each step gave, for the checks. */
struct ChunkAlignment {
    /** The parts each frame of the CTC head is split into, 1 or 2, or 0 where the words were not aligned. */
    int split = 0;
    /** The class forced_align() gives each frame, after the split. */
    std::vector<int32_t> path;
    /** Each label's feature frames, [start, end). */
    std::vector<std::pair<int64_t, int64_t>> spans;
    /** The words with labels, timed by the CTC head alone. */
    std::vector<WordTime> ctc;
    /** The words with labels as the result times them: placed by the word boundary head, or else the CTC head's times. */
    std::vector<WordTime> timed;
    /** Why the words have no times, or why the boundary head placed none of them, or none. */
    std::optional<std::string> error;
    /** Whether the words have no times, for a chunk whose labels need more frames than it has. */
    bool untimed = false;
};

/**
 * CohereAsrV2Processor._align_row() and _time_words(), on one chunk: the log-softmax of the CTC head's logits over the
 * chunk's frames, each frame split in two where the labels need more frames than the chunk has, torchaudio's
 * forced_align() and merge_tokens(), each word's span from its first label's start to its last one's end on the feature
 * frames, and _place_word_boundaries() over the log-sigmoids of the word boundary head's logits.
 */
class Aligner {
public:
    /** The aligner of the file `m`, whose CTC head's blank is the class `blank`. */
    Aligner(const ModelFile & m, int32_t blank);

    /**
     * The alignment of `words` on a chunk of `frames` feature frames: `ctc` holds the CTC head's logits, [classes,
     * encoder frames] in ggml order, and `boundary` the word boundary head's, [2, frames].
     */
    ChunkAlignment align(const std::vector<Word> & words, const std::vector<float> & ctc, const std::vector<float> & boundary, int64_t frames) const;

    /**
     * The seconds of a chunk of `frames` feature frames by which the official result shifts the times of the chunks after
     * it: torch's product of the frames and the hop in seconds, in float32.
     */
    double duration(int64_t frames) const;

private:
    int64_t classes_;
    int factor_, window_, min_duration_;
    int32_t blank_;
    double hop_seconds_, penalty_;
};

}  // namespace cohere_transcribe
