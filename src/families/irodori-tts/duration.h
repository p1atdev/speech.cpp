#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "graph.h"
#include "model-file.h"

namespace irodori {

/**
 * What a request asks of the length of its speech. The runtime takes `seconds` and `duration_scale`;
 * `speed` is Irodori-TTS-Server's, which divides both by it to serve OpenAI's speech API.
 */
struct LengthOptions {
    /** The length in seconds, or 0 for the length the duration predictor gives. */
    double seconds = 0;
    /** The factor of the predicted length, above 0. It cannot be given with `seconds`. */
    double duration_scale = 1;
    /** The speaking rate, which divides the length, fixed or predicted. */
    double speed = 1;

    /** Whether the length is fixed, so that the duration predictor does not run. */
    bool fixed() const { return seconds > 0; }
};

/** How long a synthesis is: the latent's frames, and the samples its audio is cut to before the cut where the latent goes flat. */
struct Length {
    int frames = 0;
    int64_t samples = 0;
};

/**
 * Where each token of a text stands among v5's tags, as duration_units.build_duration_token_layout() finds them from the
 * tokens alone: whether it adds no frames of its own (a scope tag, or a token of a closed [...] span), the [...] span it
 * belongs to, and for each kind of scope the token that opens the innermost one around it.
 */
struct TokenLayout {
    std::vector<bool> silent;
    /** The span of each token, or -1. */
    std::vector<int> unit;
    /** The first token and the end, past it, of each span, which runs over consecutive tokens. */
    std::vector<std::pair<int, int>> units;
    /** For each kind of scope, the opening token of each token's innermost scope of that kind, or -1. */
    std::vector<std::vector<int>> scope_source;
};

/** What the duration predictor's graph gives: v4's sum of the frames, or v5's parts of each token's frames. */
struct DurationGraph {
    /** v4: the frames summed over the tokens, [1]. */
    ggml_tensor * sum = nullptr;
    /** v5: each token's softplus frames, [n]; the log rate each opening token gives its scope, [n]; each span's frames, [units]. */
    ggml_tensor * frames = nullptr, * rates = nullptr, * units = nullptr;
    TokenLayout layout;
};

/**
 * The duration predictor: a stack of SwiGLU blocks over the text condition's tokens, each modulated by the speaker's
 * summary and the caption's mean. Each token contributes softplus(output) frames. In v4.1 a request without a caption
 * takes the learned null caption. In v5 the voice and the style caption each modulate without a bias, so that a missing
 * one adds nothing; a scope tag (<slow>...</slow>) adds no frames and scales those of the tokens inside it by a rate its
 * opening tag predicts, and a closed [...] span adds the frames its tokens' mean predicts, in place of theirs.
 */
class DurationPredictor {
public:
    /** The predictor of the model file `m`, which outlives it, with the bounds of the length and the speed it gives. */
    explicit DurationPredictor(const ModelFile & m);

    /**
     * The predictor's graph for a text condition [text_dim, n] of the tokens `ids`, a speaker summary [speaker_dim] and
     * the caption and style conditions [caption_dim, tokens], each null where the request has none.
     */
    DurationGraph build(Graph & g, ggml_tensor * text_state, const std::vector<int32_t> & ids, ggml_tensor * speaker_summary,
                        ggml_tensor * caption_state = nullptr, ggml_tensor * style_state = nullptr) const;

    /** The frames of each token, after the graph `d` has run: v5's, as the official token_frames() gives them. */
    std::vector<float> token_frames(const DurationGraph & d) const;

    /** The predicted frames summed over the tokens, after the graph `d` has run, in float32 as the runtime sums them. */
    float predicted_sum(const DurationGraph & d) const;

    /** Where the tokens `ids` stand among the tags. */
    TokenLayout layout(const std::vector<int32_t> & ids) const;

    /**
     * Throws, naming the option at fault, unless the options are ones the runtime takes: a speed within the model's
     * bounds, a duration scale above 0, and seconds within the model's bounds of the length that, divided by the
     * speed, still lie within them. The runtime clamps such seconds into the bounds and ignores a duration scale given
     * with seconds; both are refused here instead. A continuation's longest length leaves room in the training clip for
     * the shortest history.
     */
    void check(const LengthOptions & options, bool continuation = false) const;

    /**
     * The length the runtime synthesizes for checked options and, when they fix no length, the predicted sum.
     * Fixed seconds give int(seconds * sample rate) samples in the frames that hold them. A prediction goes
     * through the runtime's float32 log1p and expm1, the scale in double precision and its rounding to the
     * nearest frame with half to even, and gives whole frames of samples. A prediction past the model's longest length
     * throws, naming the text, unless the scale and the speed bring it within the bounds; the runtime bounds it
     * instead. At a scale and a speed of 1 a prediction under the shortest length is raised to it, as the runtime
     * raises it; one that a scale or a speed takes outside the bounds throws, naming the scale, or the speed when the
     * scale is 1.
     */
    Length length(const LengthOptions & options, float predicted_sum, bool continuation = false) const;

    /** The frames a predicted sum gives at the options' scale and speed, before the bounds of the length. */
    double scaled_frames(const LengthOptions & options, float predicted_sum) const;

    /** The most frames a request speaks, or a continuation, which leaves room for the shortest history. */
    int longest_frames(bool continuation) const { return continuation ? continued_max_frames_ : max_frames_; }

private:
    const ModelFile & m_;
    bool null_caption_;
    std::vector<int32_t> opens_, closes_;
    float max_log_rate_ = 0;
    /** Each token's bracket code, as duration_units.bracket_code() makes it of the token's string; empty without spans. */
    std::vector<uint8_t> brackets_;
    int layers_, sample_rate_, hop_, min_frames_, max_frames_;
    double min_seconds_, max_seconds_, min_speed_, max_speed_;
    /** The longest length of a continuation, of a file that takes one. */
    double continued_max_seconds_ = 0;
    int continued_max_frames_ = 0;
    float eps_;
};

}  // namespace irodori
