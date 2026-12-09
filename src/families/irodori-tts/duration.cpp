#include "duration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "error.h"
#include "layers.h"

namespace irodori {

namespace {

/** Bit flags of a token's bracket characters, as duration_units.py names them. */
constexpr uint8_t kBracketOpen = 1, kBracketCloseFirst = 2, kBracketInsideAfter = 4, kBracketSelfClosed = 8;

/** duration_units.bracket_code() of a token's string: the flags of its "[" and "]", 0 without either. */
uint8_t bracket_code(const std::string & token) {
    std::string brackets;
    for (char c : token) {
        if (c == '[' || c == ']') brackets += c;
    }
    if (brackets.empty()) return 0;
    uint8_t code = 0;
    const size_t open = brackets.find('[');
    if (open != std::string::npos) {
        code |= kBracketOpen;
        if (brackets.find(']', open + 1) != std::string::npos) code |= kBracketSelfClosed;
    }
    if (brackets.front() == ']') code |= kBracketCloseFirst;
    if (brackets.back() == '[') code |= kBracketInsideAfter;
    return code;
}

/** The mean of the columns of `x` [width, n], [width]. */
ggml_tensor * column_mean(ggml_context * ctx, ggml_tensor * x) {
    return ggml_reshape_1d(ctx, ggml_mean(ctx, ggml_cont(ctx, ggml_transpose(ctx, x))), x->ne[0]);
}

}  // namespace

DurationPredictor::DurationPredictor(const ModelFile & m) : m_(m) {
    layers_ = (int) m.u32("irodori-tts.duration.num_layers");
    null_caption_ = m.boolean("irodori-tts.duration.null_caption");
    opens_ = m.i32_array("irodori-tts.duration.scope_open_ids");
    closes_ = m.i32_array("irodori-tts.duration.scope_close_ids");
    if (!opens_.empty()) max_log_rate_ = m.f32("irodori-tts.duration.max_log_rate");
    if (m.boolean("irodori-tts.duration.bracket_units")) {
        for (const std::string & token : m.str_array("irodori-tts.tokenizer.tokens")) brackets_.push_back(bracket_code(token));
    }
    eps_ = m.f32("irodori-tts.norm_eps");
    sample_rate_ = (int) m.u32("speech.sample_rate");
    hop_ = (int) m.u32("irodori-tts.codec.hop_length");
    min_seconds_ = m.f32("irodori-tts.length.min_seconds");
    max_seconds_ = m.f32("irodori-tts.length.max_seconds");
    min_speed_ = m.f32("irodori-tts.length.min_speed");
    max_speed_ = m.f32("irodori-tts.length.max_speed");
    min_frames_ = std::max(1, (int) std::ceil(min_seconds_ * sample_rate_ / (double) hop_));
    max_frames_ = std::max(1, (int) std::floor(max_seconds_ * sample_rate_ / (double) hop_));
    if (m.boolean("irodori-tts.prefix_condition")) {
        // History and target share the training clip, so the runtime's _load_history() lowers the longest length of a
        // continuation to leave room for the shortest history.
        const int room = (int) m.u32("irodori-tts.prefix.clip_frames") - (int) m.u32("irodori-tts.prefix.min_frames");
        continued_max_seconds_ = std::min(max_seconds_, (double) room * hop_ / sample_rate_);
        continued_max_frames_ = std::max(1, (int) std::floor(continued_max_seconds_ * sample_rate_ / (double) hop_));
    }
}

TokenLayout DurationPredictor::layout(const std::vector<int32_t> & ids) const {
    const int n = (int) ids.size();
    TokenLayout t;
    t.silent.assign(n, false);
    t.unit.assign(n, -1);
    if (!brackets_.empty()) {
        // The official build_duration_token_layout() on one row, its cumulative maxima and minima as loops.
        std::vector<uint8_t> code(n);
        for (int i = 0; i < n; i++) code[i] = brackets_[std::min<size_t>((size_t) std::max(ids[i], 0), brackets_.size() - 1)];
        std::vector<bool> inside_before(n, false), closed_at_open(n, false);
        int last_bracket = -1;
        for (int i = 0; i < n; i++) {
            inside_before[i] = last_bracket >= 0 && (code[last_bracket] & kBracketInsideAfter);
            if (code[i]) last_bracket = i;
        }
        int next = n;
        for (int i = n - 1; i >= 0; i--) {
            const bool next_closes = next < n && (code[next] & kBracketCloseFirst);
            if (code[i] & kBracketOpen) closed_at_open[i] = (code[i] & kBracketInsideAfter) ? next_closes : (code[i] & kBracketSelfClosed) != 0;
            if (code[i]) next = i;
        }
        int last_open = -1, units = 0;
        for (int i = 0; i < n; i++) {
            const bool opens = (code[i] & kBracketOpen) != 0;
            if (opens) last_open = i;
            const bool member = (inside_before[i] || opens) && last_open >= 0 && closed_at_open[last_open];
            if (!member) continue;
            if (opens) {
                units++;
                t.units.push_back({i, i + 1});
            }
            t.silent[i] = true;
            t.unit[i] = units - 1;
            if (t.units.back().second != i && t.units.back().first != i) throw std::logic_error("a [...] span of the duration predictor is not contiguous");
            t.units.back().second = i + 1;
        }
    }
    for (size_t k = 0; k < opens_.size(); k++) {
        std::vector<int> source(n, -1);
        // The depth with unmatched closes ignored, and the opening tag that brought each depth to its level.
        std::vector<int> opener;
        int depth = 0;
        for (int i = 0; i < n; i++) {
            const bool open = ids[i] == opens_[k], close = ids[i] == closes_[k];
            if (open || close) t.silent[i] = true;
            if (open) {
                depth++;
                if ((int) opener.size() < depth) opener.resize(depth, -1);
                opener[depth - 1] = i;
            } else if (close) {
                depth = std::max(0, depth - 1);
            } else if (depth > 0) {
                source[i] = opener[depth - 1];
            }
        }
        t.scope_source.push_back(std::move(source));
    }
    return t;
}

DurationGraph DurationPredictor::build(Graph & g, ggml_tensor * text_state, const std::vector<int32_t> & ids, ggml_tensor * speaker_summary,
                                       ggml_tensor * caption_state, ggml_tensor * style_state) const {
    ggml_context * ctx = g.ctx();
    const Layers l{ctx, m_, eps_};
    ggml_tensor * speaker = ggml_silu(ctx, speaker_summary);
    // The runtime's masked means over the captions' tokens, every one of which is real here.
    ggml_tensor * caption = nullptr, * style = style_state ? ggml_silu(ctx, column_mean(ctx, style_state)) : nullptr;
    if (caption_state) caption = ggml_silu(ctx, column_mean(ctx, caption_state));
    else if (null_caption_) caption = ggml_silu(ctx, m_.tensor("duration.null_caption"));
    ggml_tensor * h = l.linear(text_state, "duration.in_proj");
    const int64_t dim = h->ne[0];
    for (int i = 0; i < layers_; i++) {
        const std::string b = "duration.blk." + std::to_string(i) + ".";
        ggml_tensor * mod = l.linear(speaker, b + "mod");
        if (caption) mod = ggml_add(ctx, mod, null_caption_ ? l.linear(caption, b + "caption_mod") : mul_mat(ctx, m_.tensor(b + "caption_mod.weight"), caption));
        if (style) mod = ggml_add(ctx, mod, mul_mat(ctx, m_.tensor(b + "style_mod.weight"), style));
        auto part = [&](int k) { return ggml_view_1d(ctx, mod, dim, k * dim * ggml_element_size(mod)); };
        ggml_tensor * x = l.modulate(l.rms(h, b + "norm"), part(0), part(1));
        h = ggml_add(ctx, h, ggml_mul(ctx, l.swiglu(x, b), ggml_tanh(ctx, part(2))));
    }
    DurationGraph d;
    ggml_tensor * per_token = ggml_softplus(ctx, l.linear(l.rms(h, "duration.out_norm"), "duration.out_proj"));
    if (opens_.empty() && brackets_.empty()) {
        d.sum = ggml_sum(ctx, per_token);
        g.output(d.sum);
        return d;
    }
    d.layout = layout(ids);
    d.frames = per_token;
    g.output(d.frames);
    if (!opens_.empty()) {
        d.rates = l.linear(l.rms(h, "duration.scope_norm"), "duration.scope_proj");
        g.output(d.rates);
    }
    if (!d.layout.units.empty()) {
        ggml_tensor * means = nullptr;
        for (const auto & [first, end] : d.layout.units) {
            ggml_tensor * span = ggml_view_2d(ctx, h, dim, end - first, h->nb[1], (size_t) first * h->nb[1]);
            ggml_tensor * mean = ggml_reshape_2d(ctx, column_mean(ctx, span), dim, 1);
            means = means ? ggml_concat(ctx, means, mean, 1) : mean;
        }
        d.units = ggml_softplus(ctx, l.linear(l.rms(means, "duration.unit_norm"), "duration.unit_proj"));
        g.output(d.units);
    }
    return d;
}

std::vector<float> DurationPredictor::token_frames(const DurationGraph & d) const {
    std::vector<float> frames = Graph::read(d.frames);
    const TokenLayout & t = d.layout;
    if (d.rates) {
        const std::vector<float> alpha = Graph::read(d.rates);
        for (size_t i = 0; i < frames.size(); i++) {
            float log_rate = 0;
            for (const std::vector<int> & source : t.scope_source) log_rate += source[i] >= 0 ? alpha[source[i]] : 0.0f;
            frames[i] = frames[i] * std::exp(std::min(max_log_rate_, std::max(-max_log_rate_, log_rate)));
        }
    }
    const std::vector<float> units = d.units ? Graph::read(d.units) : std::vector<float>();
    for (size_t i = 0; i < frames.size(); i++) {
        if (t.silent[i]) frames[i] = 0;
        if (t.unit[i] >= 0) {
            const auto & [first, end] = t.units[t.unit[i]];
            frames[i] = frames[i] + units[t.unit[i]] / (float) (end - first);
        }
    }
    return frames;
}

float DurationPredictor::predicted_sum(const DurationGraph & d) const {
    if (d.sum) return Graph::read(d.sum)[0];
    float total = 0;
    for (float f : token_frames(d)) total += f;
    return total;
}

namespace {

std::string number(double v) {
    char s[32];
    std::snprintf(s, sizeof s, "%g", v);
    return s;
}

}  // namespace

void DurationPredictor::check(const LengthOptions & o, bool continuation) const {
    const double max_seconds = continuation ? continued_max_seconds_ : max_seconds_;
    if (!(o.speed >= min_speed_ && o.speed <= max_speed_)) {
        throw Error(Fault::OutOfRange, "the speed is " + number(o.speed) + "; Irodori-TTS takes a speed from " + number(min_speed_) + " to " +
                                           number(max_speed_) + ", 1 being its own rate",
                    "speed");
    }
    if (!(o.duration_scale > 0 && std::isfinite(o.duration_scale))) {
        throw Error(Fault::OutOfRange, "the duration scale is " + number(o.duration_scale) + "; give a factor above 0, 1 for the predicted length",
                    "duration_scale");
    }
    if (o.seconds == 0) return;
    if (!(o.seconds >= min_seconds_ && o.seconds <= max_seconds)) {
        throw Error(Fault::OutOfRange, "the length is " + number(o.seconds) + " s; Irodori-TTS speaks from " + number(min_seconds_) + " to " +
                                           number(max_seconds) + " s",
                    "seconds");
    }
    if (o.duration_scale != 1) {
        throw Error(Fault::InvalidArgument,
                    "a request fixes the length in seconds or scales the predicted one, not both; leave out seconds or the duration scale",
                    "seconds");
    }
    const double seconds = o.seconds / o.speed;
    if (!(seconds >= min_seconds_ && seconds <= max_seconds)) {
        throw Error(Fault::OutOfRange, "a length of " + number(seconds) + " s (seconds divided by speed) is outside the " + number(min_seconds_) +
                                           " to " + number(max_seconds) + " s that Irodori-TTS speaks; ask for a length within them",
                    "seconds");
    }
}

double DurationPredictor::scaled_frames(const LengthOptions & o, float predicted_sum) const {
    const float predicted = std::expm1(std::log1p(std::max(predicted_sum, 0.0f)));
    return std::nearbyint((double) predicted * (o.duration_scale / o.speed));
}

Length DurationPredictor::length(const LengthOptions & o, float predicted_sum, bool continuation) const {
    check(o, continuation);
    const double max_seconds = continuation ? continued_max_seconds_ : max_seconds_;
    const int max_frames = continuation ? continued_max_frames_ : max_frames_;
    // Irodori-TTS-Server divides both the fixed seconds and the duration scale by OpenAI's speed
    // (Aratako/Irodori-TTS-Server@61012c760f22f7b4a6c21c5c5f8f9e148120b6f9, src/irodori_openai_tts/app.py).
    if (o.fixed()) {
        const int64_t samples = std::max<int64_t>(1, (int64_t) (o.seconds / o.speed * sample_rate_));
        return {(int) ((samples + hop_ - 1) / hop_), samples};
    }
    const float predicted = std::expm1(std::log1p(std::max(predicted_sum, 0.0f)));
    const double seconds_per_frame = (double) hop_ / sample_rate_;
    const bool own_rate = o.duration_scale == 1 && o.speed == 1;
    const double frames = scaled_frames(o, predicted_sum);
    // The runtime bounds a longer prediction to the longest length, and the speech squeezed into it loses words: in the
    // voice none, eight short sentences predicted at 30.7 s lost two of them in 30 s, and three times that text,
    // predicted at 47 s, gave no word a recognizer found (v4.1-Small, 2026-10-08). A speed or a scale that brings the
    // length within it is the caller's own choice, which loses nothing.
    if (frames > max_frames && std::nearbyint(predicted) > max_frames) {
        throw Error(Fault::OutOfRange, "the text's speech is predicted to last " + number(predicted * seconds_per_frame) + " s" +
                                           (own_rate ? "" : ", " + number(frames * seconds_per_frame) + " s at the speed and duration scale given") +
                                           ", and Irodori-TTS speaks at most " + number(max_seconds) +
                                           " s in a request; split the text into shorter ones, such as its sentences",
                    "text");
    }
    if (own_rate) {
        // A shorter prediction is raised to the shortest length, as the runtime raises it, which adds silence.
        const int bounded = (int) std::max((double) min_frames_, frames);
        return {bounded, (int64_t) bounded * hop_};
    }
    if (!(frames >= min_frames_ && frames <= max_frames)) {
        throw Error(Fault::OutOfRange, "the predicted length of " + number(predicted * seconds_per_frame) + " s, times the duration scale and over " +
                                           "the speed, is " + number(frames * seconds_per_frame) + " s, outside the " + number(min_seconds_) +
                                           " to " + number(max_seconds) + " s that Irodori-TTS speaks; ask for a length within them",
                    o.duration_scale != 1 ? "duration_scale" : "speed");
    }
    return {(int) frames, (int64_t) frames * hop_};
}

}  // namespace irodori
