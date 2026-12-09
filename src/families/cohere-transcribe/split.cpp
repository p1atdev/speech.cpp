#include "split.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cohere_transcribe {

Splitter::Splitter(const ModelFile & m)
    : chunk_((int64_t) m.u32("cohere-transcribe.audio.chunk_samples")),
      search_((int64_t) m.u32("cohere-transcribe.audio.split_search_samples")),
      window_((int64_t) m.u32("cohere-transcribe.audio.split_window_samples")) {}

std::vector<int64_t> Splitter::bounds(const std::vector<float> & samples) const {
    const int64_t total = (int64_t) samples.size();
    std::vector<int64_t> out = {0};
    if (total <= chunk_) {
        out.push_back(total);
        return out;
    }
    for (int64_t at = 0; at < total;) {
        if (at + chunk_ >= total) {
            out.push_back(total);
            break;
        }
        const int64_t start = std::max(at, at + chunk_ - search_), end = std::min(at + chunk_, total);
        int64_t split;
        if (end <= start) {
            split = at + chunk_;
        } else if (end - start <= window_) {
            // _find_split_point_energy() of a segment no longer than a window: its middle.
            split = (start + end) / 2;
        } else {
            // The windows that start every window_ samples while a whole window and one sample more fit in the
            // segment, as range(0, len - window, window) gives them; the first of the quietest wins.
            double quietest = std::numeric_limits<double>::infinity();
            split = start;
            for (int64_t i = 0; i < end - start - window_; i += window_) {
                double sum = 0;
                for (int64_t j = 0; j < window_; j++) {
                    const double x = samples[(size_t) (start + i + j)];
                    sum += x * x;
                }
                const double energy = std::sqrt((double) (float) (sum / (double) window_));
                if (energy < quietest) {
                    quietest = energy;
                    split = start + i;
                }
            }
        }
        split = std::max(at + 1, std::min(split, total));
        out.push_back(split);
        at = split;
    }
    return out;
}

}  // namespace cohere_transcribe
