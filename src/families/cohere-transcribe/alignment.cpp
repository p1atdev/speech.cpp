#include "alignment.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// The arithmetic here is PyTorch's and NumPy's, each product and sum rounded on its own: the build compiles this file
// with floating-point contraction off, so that no compiler fuses one into a multiply-add.

namespace cohere_transcribe {

namespace {

const std::string p = "cohere-transcribe.";

/** The log-softmax of each of `frames` rows of `classes` logits, in float32 as torch computes it on the CPU. */
std::vector<float> log_softmax(const std::vector<float> & logits, int64_t classes, int64_t frames) {
    std::vector<float> out((size_t) (classes * frames));
    for (int64_t t = 0; t < frames; t++) {
        const float * row = logits.data() + t * classes;
        const float top = *std::max_element(row, row + classes);
        double sum = 0;
        for (int64_t c = 0; c < classes; c++) sum += std::exp((double) (row[c] - top));
        const float log_sum = (float) std::log(sum);
        for (int64_t c = 0; c < classes; c++) out[(size_t) (t * classes + c)] = row[c] - top - log_sum;
    }
    return out;
}

/**
 * torchaudio's forced_align() of `labels` on `frames` rows of `classes` log-probabilities, its CPU kernel in float32:
 * the class of each frame on the best path of CTC, the ties broken as the kernel breaks them.
 */
std::vector<int32_t> forced_align(const std::vector<float> & log_probs, int64_t classes, int64_t frames, const std::vector<int32_t> & labels, int32_t blank) {
    const int64_t T = frames, L = (int64_t) labels.size(), S = 2 * L + 1;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    int64_t R = 0;
    for (int64_t i = 1; i < L; i++) R += labels[(size_t) i] == labels[(size_t) i - 1];
    const auto label = [&](int64_t i) { return i % 2 == 0 ? blank : labels[(size_t) (i / 2)]; };
    const auto lp = [&](int64_t t, int32_t c) { return log_probs[(size_t) (t * classes + c)]; };
    std::vector<float> alphas((size_t) (2 * S), neg_inf);
    std::vector<int8_t> back((size_t) (T * S), -1);
    int64_t start = T - (L + R) > 0 ? 0 : 1, end = S == 1 ? 1 : 2;
    for (int64_t i = start; i < end; i++) alphas[(size_t) i] = lp(0, label(i));
    for (int64_t t = 1; t < T; t++) {
        if (T - t <= L + R) {
            if (start % 2 == 1 && start / 2 + 1 < L && labels[(size_t) (start / 2)] != labels[(size_t) (start / 2 + 1)]) start++;
            start++;
        }
        if (t <= L + R) {
            if (end % 2 == 0 && end < 2 * L && labels[(size_t) (end / 2 - 1)] != labels[(size_t) (end / 2)]) end++;
            end++;
        }
        float * cur = alphas.data() + (t % 2) * S;
        const float * prev = alphas.data() + ((t - 1) % 2) * S;
        std::fill(cur, cur + S, neg_inf);
        int64_t first = start;
        if (start == 0) {
            cur[0] = prev[0] + lp(t, blank);
            back[(size_t) (S * t)] = 0;
            first++;
        }
        for (int64_t i = first; i < end; i++) {
            const float x0 = prev[i], x1 = prev[i - 1];
            float x2 = neg_inf;
            if (i % 2 != 0 && i != 1 && labels[(size_t) (i / 2)] != labels[(size_t) (i / 2 - 1)]) x2 = prev[i - 2];
            float result;
            if (x2 > x1 && x2 > x0) {
                result = x2;
                back[(size_t) (t * S + i)] = 2;
            } else if (x1 > x0 && x1 > x2) {
                result = x1;
                back[(size_t) (t * S + i)] = 1;
            } else {
                result = x0;
                back[(size_t) (t * S + i)] = 0;
            }
            cur[i] = result + lp(t, label(i));
        }
    }
    const float * last = alphas.data() + ((T - 1) % 2) * S;
    int64_t at = last[S - 1] > last[S - 2] ? S - 1 : S - 2;
    std::vector<int32_t> path((size_t) T);
    for (int64_t t = T - 1; t >= 0; t--) {
        path[(size_t) t] = label(at);
        at -= back[(size_t) (t * S + at)];
    }
    return path;
}

/** torchaudio's merge_tokens(): the frames [start, end) of each run of one class but the blank. */
std::vector<std::pair<int64_t, int64_t>> merge_tokens(const std::vector<int32_t> & path, int32_t blank) {
    std::vector<std::pair<int64_t, int64_t>> spans;
    for (size_t start = 0; start < path.size();) {
        size_t end = start + 1;
        while (end < path.size() && path[end] == path[start]) end++;
        if (path[start] != blank) spans.push_back({(int64_t) start, (int64_t) end});
        start = end;
    }
    return spans;
}

/**
 * _place_word_boundaries(): the start and end frame of each word, start_1 < end_1 <= start_2 < end_2 <= ..., each word
 * at least `min_duration` frames long and each boundary within `window` frames of its anchor, that maximize the sum of
 * the boundary scores less `penalty` per frame away from the anchors; none where no placement keeps to these. Among
 * equal sums it chooses as NumPy's argmax and running maxima do.
 */
std::optional<std::vector<std::pair<int64_t, int64_t>>> place_word_boundaries(const std::vector<double> & start_scores, const std::vector<double> & end_scores,
                                                                              const std::vector<std::pair<int64_t, int64_t>> & anchors, int window,
                                                                              double penalty, int min_duration) {
    std::vector<std::pair<int64_t, int64_t>> out;
    if (anchors.empty()) return out;
    constexpr double unreachable = -1e18;
    const int64_t positions = (int64_t) start_scores.size();
    struct Back {
        int64_t start;
        std::vector<int64_t> index;
    };
    std::vector<Back> backs;
    int64_t previous_start = 0;
    std::vector<double> previous_values, previous_best;
    std::vector<int64_t> previous_best_index;
    for (size_t boundary = 0; boundary < 2 * anchors.size(); boundary++) {
        const int64_t anchor = boundary % 2 == 0 ? anchors[boundary / 2].first : anchors[boundary / 2].second;
        const int64_t low = std::max<int64_t>(0, anchor - window), high = std::min<int64_t>(positions - 1, anchor + window);
        if (low > high) return std::nullopt;
        const std::vector<double> & source = boundary % 2 == 0 ? start_scores : end_scores;
        std::vector<double> values((size_t) (high - low + 1));
        Back back{previous_start, std::vector<int64_t>(values.size(), 0)};
        for (int64_t q = low; q <= high; q++) {
            const double score = source[(size_t) q] - penalty * (double) std::llabs(q - anchor);
            double & v = values[(size_t) (q - low)];
            if (boundary == 0) {
                v = score;
                continue;
            }
            // An end comes at least min_duration frames after its start, a start no earlier than the previous end.
            const int64_t gap = boundary % 2 == 1 ? min_duration : 0;
            const int64_t latest = std::min(q - gap, previous_start + (int64_t) previous_values.size() - 1) - previous_start;
            const bool reachable = latest >= 0;
            const double best = reachable ? previous_best[(size_t) latest] : unreachable;
            v = best > unreachable / 2 ? score + best : unreachable;
            back.index[(size_t) (q - low)] = reachable ? previous_best_index[(size_t) latest] : 0;
        }
        if (*std::max_element(values.begin(), values.end()) < unreachable / 2) return std::nullopt;
        backs.push_back(std::move(back));
        previous_start = low;
        previous_values = values;
        previous_best.assign(values.size(), 0);
        previous_best_index.assign(values.size(), 0);
        for (size_t i = 0; i < values.size(); i++) {
            previous_best[i] = i == 0 ? values[0] : std::max(previous_best[i - 1], values[i]);
            // Among equal running maxima, the latest position.
            const int64_t index = values[i] >= previous_best[i] ? (int64_t) i : 0;
            previous_best_index[i] = i == 0 ? index : std::max(previous_best_index[i - 1], index);
        }
    }
    int64_t position = previous_start + (int64_t) (std::max_element(previous_values.begin(), previous_values.end()) - previous_values.begin());
    std::vector<int64_t> path = {position};
    int64_t window_start = previous_start;
    for (size_t boundary = 2 * anchors.size() - 1; boundary > 0; boundary--) {
        const Back & back = backs[boundary];
        position = back.start + back.index[(size_t) (position - window_start)];
        window_start = back.start;
        path.push_back(position);
    }
    std::reverse(path.begin(), path.end());
    for (size_t word = 0; word < anchors.size(); word++) out.push_back({path[2 * word], path[2 * word + 1]});
    return out;
}

}  // namespace

Aligner::Aligner(const ModelFile & m, int32_t blank)
    : classes_((int64_t) m.str_array(p + "alignment.tokenizer.tokens").size()),
      factor_(m.size(p + "encoder.subsampling_factor")),
      window_(m.size(p + "alignment.window_frames")),
      min_duration_(m.size(p + "alignment.min_duration_frames")),
      blank_(blank),
      hop_seconds_((double) m.size(p + "frontend.hop_length") / (double) m.u32("speech.sample_rate")),
      penalty_(m.f64(p + "alignment.penalty")) {}

double Aligner::duration(int64_t frames) const {
    return (double) ((float) frames * (float) hop_seconds_);
}

ChunkAlignment Aligner::align(const std::vector<Word> & words, const std::vector<float> & ctc, const std::vector<float> & boundary, int64_t frames) const {
    ChunkAlignment out;
    std::vector<int32_t> labels;
    for (const Word & w : words) labels.insert(labels.end(), w.labels.begin(), w.labels.end());
    if (labels.empty()) return out;
    int64_t repeats = 0;
    for (size_t i = 1; i < labels.size(); i++) repeats += labels[i] == labels[i - 1];
    const int64_t encoded = (frames + factor_ - 1) / factor_, needed = (int64_t) labels.size() + repeats;
    if ((int64_t) ctc.size() < encoded * classes_ || (int64_t) boundary.size() < 2 * frames) {
        throw std::logic_error("the alignment heads gave fewer frames than the chunk has");
    }
    // A frame per label, and one between repeated labels; for faster speech, each frame is split in two.
    out.split = encoded >= needed ? 1 : 2 * encoded >= needed ? 2 : 0;
    if (out.split == 0) {
        out.untimed = true;
        out.error = std::to_string(encoded) + " frames of the CTC head are too few for " + std::to_string(labels.size()) + " labels with " +
                    std::to_string(repeats) + " adjacent repeats, even with each frame split in two";
        return out;
    }
    const std::vector<float> log_probs = log_softmax(ctc, classes_, encoded);
    std::vector<float> split_probs;
    for (int64_t t = 0; t < encoded; t++) {
        for (int s = 0; s < out.split; s++) split_probs.insert(split_probs.end(), log_probs.begin() + t * classes_, log_probs.begin() + (t + 1) * classes_);
    }
    out.path = forced_align(split_probs, classes_, encoded * out.split, labels, blank_);
    const int64_t step = factor_ / out.split;
    for (const auto & [start, end] : merge_tokens(out.path, blank_)) out.spans.push_back({start * step, end * step});

    // Each word's first feature frame and its end.
    std::vector<std::pair<int64_t, int64_t>> anchors;
    size_t next = 0;
    for (size_t w = 0; w < words.size(); w++) {
        if (words[w].labels.empty()) continue;
        anchors.push_back({out.spans[next].first, out.spans[next + words[w].labels.size() - 1].second});
        next += words[w].labels.size();
        // The head's last frame can pass the end of the audio.
        out.ctc.push_back({w, (double) anchors.back().first * hop_seconds_, (double) std::min(anchors.back().second, frames) * hop_seconds_});
    }
    // The log-sigmoids of a word starting and ending at each feature frame, and the last frame's again, where the last word
    // can end.
    std::vector<double> starts((size_t) frames + 1), ends((size_t) frames + 1);
    for (int64_t t = 0; t <= frames; t++) {
        const int64_t f = std::min(t, frames - 1);
        for (int k = 0; k < 2; k++) {
            const float x = boundary[(size_t) (2 * f + k)];
            (k == 0 ? starts : ends)[(size_t) t] = (double) (std::min(0.0f, x) - std::log1p(std::exp(-std::fabs(x))));
        }
    }
    const auto placed = place_word_boundaries(starts, ends, anchors, window_, penalty_, min_duration_);
    if (!placed) {
        out.timed = out.ctc;
        out.error = "no placement of the word boundaries keeps " + std::to_string(anchors.size()) + " words in " + std::to_string(frames) +
                    " frames at least " + std::to_string(min_duration_) + " frames long within " + std::to_string(window_) +
                    " frames of the CTC head's times; the words keep the CTC head's times";
        return out;
    }
    for (size_t i = 0; i < out.ctc.size(); i++) {
        out.timed.push_back({out.ctc[i].word, (double) (*placed)[i].first * hop_seconds_, (double) (*placed)[i].second * hop_seconds_});
    }
    return out;
}

}  // namespace cohere_transcribe
