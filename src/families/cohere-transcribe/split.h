#pragma once

#include <cstdint>
#include <vector>

#include "model-file.h"

namespace cohere_transcribe {

/**
 * The cut of long audio into chunks that CohereAsrFeatureExtractor makes (_split_audio_chunks_energy()): from the
 * start, a chunk of audio.chunk_samples ends at the quietest window of audio.split_window_samples, by its RMS, among
 * those that start in the last audio.split_search_samples of it; the audio left after the last cut that fits in a chunk
 * is the last chunk. Audio of one chunk or less stays whole.
 */
class Splitter {
public:
    explicit Splitter(const ModelFile & m);

    /** The bounds of the chunks of `samples`, from 0 to its length: the first sample of each chunk and the end. */
    std::vector<int64_t> bounds(const std::vector<float> & samples) const;

private:
    int64_t chunk_, search_, window_;
};

}  // namespace cohere_transcribe
