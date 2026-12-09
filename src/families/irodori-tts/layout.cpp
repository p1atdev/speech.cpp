#include "layout.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "codec.h"
#include "error.h"

namespace irodori {

namespace {

/**
 * How the layout stores a tensor in a file of each weight type: a matrix or embedding of the model,
 * which ggml_mul_mat() and ggml_get_rows() alone read, in the file's type, which 0.7's reader of layout 1 took in Q8_0,
 * F16 and F32; and the codec, which encodes the voices' references and decodes the speech, the norms, the biases and
 * the rest in F32 in every file, as the released files hold them.
 */
const Storage kMatrix = quantized_storage({{GGML_TYPE_F32, kFirstLayoutRelease},
                                           {GGML_TYPE_F16, kFirstLayoutRelease},
                                           {GGML_TYPE_Q8_0, kFirstLayoutRelease},
                                           {GGML_TYPE_Q6_K, "0.8.0"},
                                           {GGML_TYPE_Q5_K, "0.8.0"},
                                           {GGML_TYPE_Q4_K, "0.8.0"}});
const Storage kF32 = float32_storage();

/**
 * The widths DACVAE fixes in its code rather than in its configuration: 7 for the first and the last convolution and
 * a residual unit's first, 3 for the encoder's last, and 1 for a residual unit's second and the decoder's input
 * projection.
 */
constexpr int64_t kConvWidth = 7;
constexpr int64_t kEncoderOutWidth = 3;

void require(bool condition, const ModelFile & m, const std::string & what) {
    if (!condition) throw Error(Fault::File, m.path() + ": " + what + "; " + m.remedy());
}

/** Checks that `width_key` splits into `heads_key` heads of an even width, which RoPE turns in pairs. */
void require_heads(const ModelFile & m, const std::string & width_key, int width, const std::string & heads_key, int heads) {
    require(width % heads == 0 && width / heads % 2 == 0, m,
            width_key + " does not split into " + heads_key + " heads of an even width, which RoPE turns in pairs");
}

/**
 * The strides of the codec's encoder or decoder blocks, whose convolutions of width 2s are padded by s / 2 on either
 * side: each even, and together the codec's hop length.
 */
std::vector<int32_t> strides(const ModelFile & m, const std::string & key, uint32_t hop) {
    const std::vector<int32_t> s = m.i32_array(key);
    int64_t product = 1;
    for (int32_t r : s) {
        require(r >= 2 && r % 2 == 0, m, key + " holds a stride that is odd or below 2");
        product = std::min<int64_t>(product * r, (int64_t) hop + 1);
    }
    require(product == hop, m, key + " does not multiply to irodori-tts.codec.hop_length");
    return s;
}

/** The residual units of a codec block of `c` channels, "<prefix>res.<j>." each. */
void add_residual_units(std::vector<TensorSpec> & t, const std::string & prefix, int64_t c) {
    add_numbered(t, prefix + "res.", kCodecResidualUnits,
                 {{"snake1.alpha", {c}, kF32}, {"snake1.inv_alpha", {c}, kF32}, {"conv1.weight", {c, c, kConvWidth}, kF32},
                  {"conv1.bias", {c}, kF32},   {"snake2.alpha", {c}, kF32},     {"snake2.inv_alpha", {c}, kF32},
                  {"conv2.weight", {c, c, 1}, kF32}, {"conv2.bias", {c}, kF32}});
}

/**
 * A condition made of ModernBERT's `hidden` channels by a PretrainedConditionProjector, "<prefix>proj.*", whose residual
 * MLP is `width` wide, to `out` channels, and its norm, "<prefix>norm".
 */
void add_projector(std::vector<TensorSpec> & t, const std::string & prefix, int64_t hidden, int64_t width, int64_t out) {
    add_block(t, prefix,
              {{"proj.weight", {hidden, out}, kMatrix},
               {"proj.bias", {out}, kF32},
               {"proj.res_norm", {hidden}, kF32},
               {"proj.res_up.weight", {hidden, width}, kMatrix},
               {"proj.res_up.bias", {width}, kF32},
               {"proj.res_down.weight", {width, out}, kMatrix},
               {"proj.res_down.bias", {out}, kF32},
               {"norm", {out}, kF32}});
}

/** The tensors of ModernBERT-ja of `hidden` channels, `layers` layers and a feed-forward layer `ffn` wide, "<prefix>*". */
void add_modernbert(std::vector<TensorSpec> & t, const std::string & prefix, int64_t hidden, int64_t pieces, int layers, int64_t ffn) {
    const int64_t th = hidden;
    t.push_back({prefix + "embd", {th, pieces}, kMatrix});
    t.push_back({prefix + "embd_norm", {th}, kF32});
    t.push_back({prefix + "final_norm", {th}, kF32});
    add_numbered(t, prefix + "blk.", layers,
                 {{"attn_q", {th, th}, kMatrix},    {"attn_k", {th, th}, kMatrix},           {"attn_v", {th, th}, kMatrix},
                  {"attn_out", {th, th}, kMatrix},  {"ffn_norm", {th}, kF32},                {"ffn_act", {th, ffn}, kMatrix},
                  {"ffn_gate", {th, ffn}, kMatrix}, {"ffn_down", {ffn, th}, kMatrix}});
    // ModernBERT normalizes the attention's input of every layer but the first.
    for (int l = 1; l < layers; l++) t.push_back({prefix + "blk." + std::to_string(l) + ".attn_norm", {th}, kF32});
}

/**
 * The tensors of a latent encoder (the speaker's or the preceding audio's), "<prefix>*": its input projection of
 * patches of `in` values, its blocks of `dim` channels in `heads` heads with a feed-forward layer `ffn` wide, and its
 * norm.
 */
void add_latent_encoder(std::vector<TensorSpec> & t, const std::string & prefix, int64_t in, int64_t dim, int heads, int layers, int64_t ffn) {
    const int64_t head = dim / heads;
    add_block(t, prefix, {{"in_proj.weight", {in, dim}, kMatrix}, {"in_proj.bias", {dim}, kF32}, {"norm", {dim}, kF32}});
    add_numbered(t, prefix + "blk.", layers,
                 {{"attn_norm", {dim}, kF32},
                  {"attn_q", {dim, dim}, kMatrix},
                  {"attn_k", {dim, dim}, kMatrix},
                  {"attn_v", {dim, dim}, kMatrix},
                  {"attn_o", {dim, dim}, kMatrix},
                  {"attn_gate", {dim, dim}, kMatrix},
                  {"q_norm", {head, heads}, kF32},
                  {"k_norm", {head, heads}, kF32},
                  {"ffn_norm", {dim}, kF32},
                  {"ffn_gate", {dim, ffn}, kMatrix},
                  {"ffn_up", {dim, ffn}, kMatrix},
                  {"ffn_down", {ffn, dim}, kMatrix}});
}

/** Reads every key of the model layout, checks the ones that must agree, and names the tensors they call for. */
std::vector<TensorSpec> model_tensors(const ModelFile & m) {
    check_model_keys(m, "synthesis", "checked");
    const std::string p = "irodori-tts.";
    const bool meanflow = m.one_of(p + "flow", {"meanflow", "rf_velocity"}) == "meanflow";
    const int latent = m.size(p + "latent_dim");
    m.f32(p + "norm_eps");
    m.f32(p + "rope_theta");
    m.boolean(p + "pad_last_patch");
    const bool gemma = m.one_of(p + "text.backbone", {"modernbert", "t5gemma2"}) == "t5gemma2";
    const int text_hidden = m.size(p + "text.hidden_size"), text_heads = m.size(p + "text.num_heads"), text_dim = m.size(p + "text.dim");
    int text_kv_heads = text_heads, text_head = 0;
    if (gemma) {
        text_kv_heads = m.size(p + "text.num_kv_heads");
        text_head = m.size(p + "text.head_dim");
        require(text_head % 2 == 0 && text_heads % text_kv_heads == 0, m,
                "irodori-tts.text.head_dim is odd, which RoPE turns in pairs, or irodori-tts.text.num_heads is not a multiple of "
                "irodori-tts.text.num_kv_heads");
        for (const char * key : {"window_before", "window_after", "eoi_id"}) m.u32(p + "text." + key);
        const float scale = m.f32(p + "text.rope_scale_global"), scalar = m.f32(p + "text.query_pre_attn_scalar");
        require(scale > 0 && std::isfinite(scale) && scalar > 0 && std::isfinite(scalar), m,
                "irodori-tts.text.rope_scale_global or irodori-tts.text.query_pre_attn_scalar is not finite and above 0");
    } else {
        require_heads(m, p + "text.hidden_size", text_hidden, p + "text.num_heads", text_heads);
        text_head = text_hidden / text_heads;
        m.u32(p + "text.window");
    }
    m.u32(p + "text.max_tokens");
    m.one_of(p + "text.normalizer", {"v4", "v5"});
    const bool tags = m.boolean(p + "text.tags");
    for (const char * key : {"norm_eps", "rope_theta_global", "rope_theta_local"}) m.f32(p + "text." + key);
    const int text_layers = m.count(p + "text.num_layers");
    require(m.i32_array(p + "text.layer_global").size() == (size_t) text_layers, m, "irodori-tts.text.layer_global does not have one entry per layer");
    const int speaker_dim = m.size(p + "speaker.dim"), speaker_heads = m.size(p + "speaker.num_heads");
    require_heads(m, p + "speaker.dim", speaker_dim, p + "speaker.num_heads", speaker_heads);
    const int patch = m.size(p + "speaker.patch_size"), speaker_layers = m.count(p + "speaker.num_layers");
    const int duration_layers = m.count(p + "duration.num_layers");
    const int dit_dim = m.size(p + "dit.dim"), dit_heads = m.size(p + "dit.num_heads");
    require_heads(m, p + "dit.dim", dit_dim, p + "dit.num_heads", dit_heads);
    const int timestep = m.size(p + "dit.timestep_dim"), dit_layers = m.count(p + "dit.num_layers");
    const bool null_speaker = m.boolean(p + "duration.null_speaker");
    const bool null_caption = m.boolean(p + "duration.null_caption");
    const std::vector<int32_t> opens = m.i32_array(p + "duration.scope_open_ids"), closes = m.i32_array(p + "duration.scope_close_ids");
    require(opens.size() == closes.size(), m, "irodori-tts.duration.scope_open_ids and scope_close_ids do not have one id each per scope");
    const bool scopes = !opens.empty(), units = m.boolean(p + "duration.bracket_units");
    if (scopes) {
        const float rate = m.f32(p + "duration.max_log_rate");
        require(rate > 0 && std::isfinite(rate), m, "irodori-tts.duration.max_log_rate is not finite and above 0");
    }
    const int caption_dim = m.size(p + "caption.dim");
    const bool caption = m.boolean(p + "caption_condition");
    bool own_backbone = false;
    if (caption) {
        m.size(p + "caption.max_tokens");
        own_backbone = m.one_of(p + "caption.backbone", {"text", "own"}) == "own";
        require(!own_backbone || !gemma, m, "irodori-tts.caption.backbone is own, which is ModernBERT-ja's, and the text's backbone is T5Gemma 2");
        m.str(p + "caption.prefix");
    }
    const bool style = m.boolean(p + "style_condition");
    if (style) {
        require(caption, m, "irodori-tts.style_condition is true without the caption condition, whose backbone the style shares");
        m.size(p + "style.max_tokens");
        m.str(p + "style.prefix");
    }
    const bool prefix = m.boolean(p + "prefix_condition");
    int prefix_dim = 0, prefix_heads = 0, prefix_layers = 0, prefix_patch = 0;
    if (prefix) {
        prefix_dim = m.size(p + "prefix.dim");
        prefix_heads = m.size(p + "prefix.num_heads");
        require_heads(m, p + "prefix.dim", prefix_dim, p + "prefix.num_heads", prefix_heads);
        prefix_layers = m.count(p + "prefix.num_layers");
        prefix_patch = m.size(p + "prefix.patch_size");
        const int most = m.size(p + "prefix.max_frames"), clip = m.size(p + "prefix.clip_frames"), room = m.size(p + "prefix.min_frames");
        m.size(p + "prefix.decode_frames");
        m.f32(p + "prefix.lufs");
        require(most <= clip && room < clip, m,
                "irodori-tts.prefix.max_frames is past prefix.clip_frames, or prefix.min_frames leaves no room for a target in it");
    }
    m.size(p + "sampler.default_steps");
    if (!meanflow) {
        for (const char * key : {"cfg_text", "cfg_speaker", "cfg_min_t", "cfg_max_t", "speaker_kv_min_t"}) m.f32(p + "sampler." + key);
        m.boolean(p + "sampler.joint_guidance");
        if (caption) {
            m.f32(p + "sampler.cfg_caption");
            m.f32(p + "sampler.cfg_min_t_caption");
        }
        if (style) {
            m.f32(p + "sampler.cfg_style");
            m.f32(p + "sampler.cfg_min_t_style");
        }
        if (tags) {
            m.f32(p + "sampler.cfg_tag");
            m.f32(p + "sampler.cfg_min_t_tag");
        }
    }
    const float min_seconds = m.f32(p + "length.min_seconds"), max_seconds = m.f32(p + "length.max_seconds");
    const float min_speed = m.f32(p + "length.min_speed"), max_speed = m.f32(p + "length.max_speed");
    require(min_seconds > 0 && min_seconds <= max_seconds && std::isfinite(max_seconds) && min_speed > 0 && min_speed <= max_speed &&
                std::isfinite(max_speed),
            m, "the bounds of irodori-tts.length are not finite, above 0 and in order");
    m.f32(p + "reference.max_seconds");
    m.f32(p + "reference.lufs");
    m.u32(p + "tail.window");
    m.f32(p + "tail.std_threshold");
    m.f32(p + "tail.mean_threshold");
    const size_t pieces = m.str_array(p + "tokenizer.tokens").size();
    if (m.one_of(p + "tokenizer.model", {"unigram", "bpe"}) == "bpe") {
        const std::vector<int32_t> left = m.i32_array(p + "tokenizer.merges_left"), right = m.i32_array(p + "tokenizer.merges_right");
        require(left.size() == right.size(), m, "irodori-tts.tokenizer.merges_left and merges_right do not have one piece each per merge");
        for (size_t i = 0; i < left.size(); i++) {
            require(left[i] >= 0 && (size_t) left[i] < pieces && right[i] >= 0 && (size_t) right[i] < pieces, m, "a merge of the tokenizer is not of pieces");
        }
    }
    const std::vector<int32_t> added = m.i32_array(p + "tokenizer.added_ids");
    for (int32_t id : added) require(id >= 0 && (size_t) id < pieces, m, "an added token is not a piece");
    if (m.str(p + "tokenizer.model") == "unigram") {
        // The Unigram model scores its own pieces; the added tokens after them are split out of the text before it runs.
        const size_t scored = m.f64_array(p + "tokenizer.scores").size();
        require(scored <= pieces, m, "irodori-tts.tokenizer.scores has more scores than there are pieces");
        for (size_t id = scored; id < pieces; id++) {
            require(std::find(added.begin(), added.end(), (int32_t) id) != added.end(), m,
                    "the piece " + std::to_string(id) + " of the tokenizer has no score and is not an added token");
        }
    }
    for (size_t i = 0; i < opens.size(); i++) {
        require(opens[i] >= 0 && (size_t) opens[i] < pieces && closes[i] >= 0 && (size_t) closes[i] < pieces, m,
                "a scope of irodori-tts.duration is not of pieces");
    }
    require(m.u32(p + "tokenizer.bos_id") < pieces && m.u32(p + "tokenizer.unknown_id") < pieces, m,
            "the tokenizer's <s> or unknown piece is not a piece");
    const uint32_t hop = m.u32(p + "codec.hop_length");
    const std::vector<int32_t> encoder_rates = strides(m, p + "codec.encoder_rates", hop);
    const std::vector<int32_t> decoder_rates = strides(m, p + "codec.decoder_rates", hop);
    require(m.str(p + "codec.sha256").size() == 64, m, "irodori-tts.codec.sha256 is not a SHA-256 in hexadecimal");
    const bool sref = m.boolean(p + "sref");
    int sref_latent = 0, sref_tokens = 0, sref_h1 = 0, sref_h2 = 0, sref_bands = 0, sref_components = 0;
    bool sref_rms_cal = false;
    if (sref) {
        sref_latent = m.size(p + "sref.latent_dim");
        sref_tokens = m.size(p + "sref.num_tokens");
        sref_h1 = m.size(p + "sref.hidden_dim_1");
        sref_h2 = m.size(p + "sref.hidden_dim_2");
        sref_rms_cal = m.boolean(p + "sref.rms_calibration");
        m.one_of(p + "sref.prior", {"gmm"});
        sref_bands = m.size(p + "sref.gmm.num_bands");
        sref_components = m.size(p + "sref.gmm.num_components");
    }

    // The widths of the feed-forward layers of ModernBERT, its projectors, the speaker encoder and the DiT, of the
    // duration predictor, of the rank of the DiT's AdaLN, and of the codec's first convolution, its latent and its
    // decoder have no key: each is the width of one tensor, which the others are checked against.
    const int64_t text_ffn = m.width(gemma ? "text.blk.0.ffn_gate" : "text.blk.0.ffn_act", 1), projector = m.width("text.proj.res_up.weight", 1);
    const int64_t prefix_ffn = prefix ? m.width("prefix.blk.0.ffn_gate", 1) : 0;
    const int64_t speaker_ffn = m.width("speaker.blk.0.ffn_gate", 1), duration = m.width("duration.in_proj.weight", 1);
    const int64_t dit_ffn = m.width("dit.blk.0.ffn_gate", 1), rank = m.width("dit.blk.0.attn_ada.shift.down", 1);
    const int64_t first = m.width("codec.enc.conv_in.weight", 1), codec_latent = m.width("codec.enc.conv_out.weight", 1);
    const int64_t decoder = m.width("codec.dec.conv_in.weight", 1);
    std::vector<int64_t> encoder_channels = {first}, decoder_channels = {decoder};
    for (int32_t r : encoder_rates) {
        require(encoder_channels.back() <= INT_MAX / r, m,
                "codec.enc.conv_in.weight has " + std::to_string(first) + " outputs, which the encoder's blocks widen past any tensor's");
        encoder_channels.push_back(2 * encoder_channels.back());
    }
    for (size_t b = 0; b < decoder_rates.size(); b++) {
        require(decoder_channels.back() % 2 == 0, m,
                "codec.dec.conv_in.weight has " + std::to_string(decoder) + " outputs, which the decoder's blocks cannot each halve");
        decoder_channels.push_back(decoder_channels.back() / 2);
    }

    const int64_t th = text_hidden, td = text_dim, cd = caption_dim, sd = speaker_dim, xd = dit_dim, ld = latent;
    std::vector<TensorSpec> t = {{"duration.in_proj.weight", {td, duration}, kMatrix},
                                 {"duration.in_proj.bias", {duration}, kF32},
                                 {"duration.out_norm", {duration}, kF32},
                                 {"duration.out_proj.weight", {duration, 1}, kF32},
                                 {"duration.out_proj.bias", {1}, kF32},
                                 {"dit.in_proj.weight", {ld, xd}, kF32},
                                 {"dit.in_proj.bias", {xd}, kF32},
                                 {"dit.out_norm", {xd}, kF32},
                                 {"dit.out_proj.weight", {xd, ld}, kMatrix},
                                 {"dit.out_proj.bias", {ld}, kF32}};
    add_projector(t, "text.", th, projector, td);
    if (caption) add_projector(t, "caption.", th, m.width("caption.proj.res_up.weight", 1), cd);
    if (style) add_projector(t, "style.", th, m.width("style.proj.res_up.weight", 1), cd);
    if (own_backbone) add_modernbert(t, "caption.", th, (int64_t) pieces, text_layers, m.width("caption.blk.0.ffn_act", 1));
    if (gemma) {
        const int64_t q = (int64_t) text_head * text_heads, kv = (int64_t) text_head * text_kv_heads;
        add_block(t, "text.", {{"embd", {th, (int64_t) pieces}, kMatrix}, {"embd_eoi", {th}, kF32}, {"final_norm", {th}, kF32}});
        add_numbered(t, "text.blk.", text_layers,
                     {{"attn_norm", {th}, kF32},
                      {"attn_q", {th, q}, kMatrix},
                      {"attn_k", {th, kv}, kMatrix},
                      {"attn_v", {th, kv}, kMatrix},
                      {"attn_q_norm", {text_head}, kF32},
                      {"attn_k_norm", {text_head}, kF32},
                      {"attn_out", {q, th}, kMatrix},
                      {"attn_post_norm", {th}, kF32},
                      {"ffn_norm", {th}, kF32},
                      {"ffn_gate", {th, text_ffn}, kMatrix},
                      {"ffn_up", {th, text_ffn}, kMatrix},
                      {"ffn_down", {text_ffn, th}, kMatrix},
                      {"ffn_post_norm", {th}, kF32}});
    } else {
        add_modernbert(t, "text.", th, (int64_t) pieces, text_layers, text_ffn);
    }
    add_latent_encoder(t, "speaker.", ld * patch, sd, speaker_heads, speaker_layers, speaker_ffn);
    if (prefix) add_latent_encoder(t, "prefix.", (int64_t) ld * prefix_patch, prefix_dim, prefix_heads, prefix_layers, prefix_ffn);
    if (null_speaker) t.push_back({"duration.null_speaker", {sd}, kF32});
    if (null_caption) t.push_back({"duration.null_caption", {cd}, kF32});
    if (scopes) add_block(t, "duration.", {{"scope_norm", {duration}, kF32}, {"scope_proj.weight", {duration, 1}, kF32}, {"scope_proj.bias", {1}, kF32}});
    if (units) add_block(t, "duration.", {{"unit_norm", {duration}, kF32}, {"unit_proj.weight", {duration, 1}, kF32}, {"unit_proj.bias", {1}, kF32}});
    // A duration block's feed-forward layer is as wide as the block.
    add_numbered(t, "duration.blk.", duration_layers,
                 {{"norm", {duration}, kF32},
                  {"mod.weight", {sd, 3 * duration}, kMatrix},
                  {"mod.bias", {3 * duration}, kF32},
                  {"caption_mod.weight", {cd, 3 * duration}, kMatrix},
                  {"ffn_gate", {duration, duration}, kMatrix},
                  {"ffn_up", {duration, duration}, kMatrix},
                  {"ffn_down", {duration, duration}, kMatrix}});
    // v4's caption modulation has a bias; v5's voice and style modulations have none, so that a missing caption adds
    // nothing.
    if (null_caption) add_numbered(t, "duration.blk.", duration_layers, {{"caption_mod.bias", {3 * duration}, kF32}});
    if (style) add_numbered(t, "duration.blk.", duration_layers, {{"style_mod.weight", {cd, 3 * duration}, kMatrix}});
    const auto add_condition = [&](const std::string & prefix) {
        add_block(t, prefix, {{"0", {timestep, xd}, kMatrix}, {"1", {xd, xd}, kMatrix}, {"2", {xd, 3 * xd}, kMatrix}});
    };
    add_condition("dit.cond.");
    if (meanflow) add_condition("dit.delta_cond.");
    const int64_t dit_head = xd / dit_heads;
    add_numbered(t, "dit.blk.", dit_layers,
                 {{"attn_q", {xd, xd}, kMatrix},
                  {"attn_k", {xd, xd}, kMatrix},
                  {"attn_v", {xd, xd}, kMatrix},
                  {"attn_o", {xd, xd}, kMatrix},
                  {"attn_gate", {xd, xd}, kMatrix},
                  {"attn_k_text", {td, xd}, kMatrix},
                  {"attn_v_text", {td, xd}, kMatrix},
                  {"attn_k_speaker", {sd, xd}, kMatrix},
                  {"attn_v_speaker", {sd, xd}, kMatrix},
                  {"q_norm", {dit_head, dit_heads}, kF32},
                  {"k_norm", {dit_head, dit_heads}, kF32},
                  {"ffn_gate", {xd, dit_ffn}, kMatrix},
                  {"ffn_up", {xd, dit_ffn}, kMatrix},
                  {"ffn_down", {dit_ffn, xd}, kMatrix}});
    if (caption) add_numbered(t, "dit.blk.", dit_layers, {{"attn_k_caption", {cd, xd}, kMatrix}, {"attn_v_caption", {cd, xd}, kMatrix}});
    if (style) add_numbered(t, "dit.blk.", dit_layers, {{"attn_k_style", {cd, xd}, kMatrix}, {"attn_v_style", {cd, xd}, kMatrix}});
    if (prefix) add_numbered(t, "dit.blk.", dit_layers, {{"attn_k_prefix", {prefix_dim, xd}, kMatrix}, {"attn_v_prefix", {prefix_dim, xd}, kMatrix}});
    for (const char * ada : {"attn_ada.", "ffn_ada."}) {
        for (const char * part : {"shift.", "scale.", "gate."}) {
            const std::string name = std::string(ada) + part;
            add_numbered(t, "dit.blk.", dit_layers,
                         {{name + "down", {xd, rank}, kMatrix}, {name + "up.weight", {rank, xd}, kMatrix}, {name + "up.bias", {xd}, kF32}});
        }
    }

    const int64_t e = encoder_channels.back(), out = decoder_channels.back();
    add_block(t, "codec.",
              {{"enc.conv_in.weight", {1, first, kConvWidth}, kF32},
               {"enc.conv_in.bias", {first}, kF32},
               {"enc.snake.alpha", {e}, kF32},
               {"enc.snake.inv_alpha", {e}, kF32},
               {"enc.conv_out.weight", {e, codec_latent, kEncoderOutWidth}, kF32},
               {"enc.conv_out.bias", {codec_latent}, kF32},
               {"bottleneck.mean.weight", {codec_latent, ld}, kF32},
               {"bottleneck.mean.bias", {ld}, kF32},
               {"dec.in_proj.weight", {ld, codec_latent, 1}, kF32},
               {"dec.in_proj.bias", {codec_latent}, kF32},
               {"dec.conv_in.weight", {codec_latent, decoder, kConvWidth}, kF32},
               {"dec.conv_in.bias", {decoder}, kF32},
               {"dec.out_snake.alpha", {out}, kF32},
               {"dec.out_snake.inv_alpha", {out}, kF32},
               {"dec.conv_out.weight", {out, 1, kConvWidth}, kF32},
               {"dec.conv_out.bias", {1}, kF32}});
    for (size_t b = 0; b < encoder_rates.size(); b++) {
        // A block's strided convolution is stored as its two halves, [s * in, out] each.
        const int64_t c = encoder_channels[b], s = encoder_rates[b];
        const std::string prefix = "codec.enc.blk." + std::to_string(b) + ".";
        add_block(t, prefix,
                  {{"snake.alpha", {c}, kF32},
                   {"snake.inv_alpha", {c}, kF32},
                   {"down.first", {s * c, 2 * c}, kF32},
                   {"down.second", {s * c, 2 * c}, kF32},
                   {"down.bias", {2 * c}, kF32}});
        add_residual_units(t, prefix, c);
    }
    for (size_t b = 0; b < decoder_rates.size(); b++) {
        const int64_t in = decoder_channels[b], o = decoder_channels[b + 1];
        const std::string prefix = "codec.dec.blk." + std::to_string(b) + ".";
        add_block(t, prefix,
                  {{"snake.alpha", {in}, kF32},
                   {"snake.inv_alpha", {in}, kF32},
                   {"up.weight", {in, o, 2 * (int64_t) decoder_rates[b]}, kF32},
                   {"up.bias", {o}, kF32}});
        add_residual_units(t, prefix, o);
    }
    if (sref) {
        const int64_t ul = sref_latent, ut = sref_tokens, h1 = sref_h1, h2 = sref_h2;
        require(ut <= INT_MAX / sd, m, "irodori-tts.sref.num_tokens * irodori-tts.speaker.dim overflows");
        add_block(t, "sref.dec.",
                  {{"mean_anchor", {sd, ut}, kF32},
                   {"fc1.weight", {ul, h1}, kMatrix},
                   {"fc1.bias", {h1}, kF32},
                   {"ln1.weight", {h1}, kF32},
                   {"ln1.bias", {h1}, kF32},
                   {"fc2.weight", {h1, h2}, kMatrix},
                   {"fc2.bias", {h2}, kF32},
                   {"ln2.weight", {h2}, kF32},
                   {"ln2.bias", {h2}, kF32},
                   {"fc_out.weight", {h2, ut * sd}, kMatrix},
                   {"fc_out.bias", {ut * sd}, kF32}});
        if (sref_rms_cal) t.push_back({"sref.dec.rms_scale", {ut}, kF32});
        add_block(t, "sref.prior.gmm.",
                  {{"weights", {sref_components, sref_bands}, kF32},
                   {"means", {ul, sref_components, sref_bands}, kF32},
                   {"stds", {ul, sref_components, sref_bands}, kF32}});
    }
    return t;
}

/**
 * Layout 1 of a model file, which releases from 0.7.0 read, holds neither the null speaker nor the caption's encoder and has no time at
 * which a request's scaling of the speaker ends. A file of it speaks with a reference and no caption, its duration
 * predictor's caption is as wide as the text condition, as layout 1 checked it, and its RF model ends the scaling at the
 * runtime's 0.9 that layout 2 writes, since every layout 1 file was converted from the runtime at 89f9d8f.
 *
 * Layouts 1 and 2 name neither the text backbone nor the tokenizer's model: every file of them holds v4.1-Small's
 * ModernBERT-ja and its Unigram tokenizer.
 *
 * Layouts 1 to 3 hold v4 alone, whose keys of layout 4 reference/irodori-tts/convert.py writes: the last partial patch
 * of a latent left out, v4's normalization of the text without tags, the caption's modulation of the duration
 * predictor with its bias and null caption, no scopes or bracket units, a caption on the text's backbone without a
 * prefix, no style or preceding audio, and RF's guidance with the joint mode and one range for every condition.
 */
void upgrade(ModelFile & m) {
    const std::string p = "irodori-tts.";
    if (m.layout_version() < 2) {
        m.upgrade_bool(p + "duration.null_speaker", false);
        m.upgrade_bool(p + "caption_condition", false);
        m.upgrade_u32(p + "caption.dim", m.u32(p + "text.dim"));
        if (m.str(p + "flow") == "rf_velocity") m.upgrade_f32(p + "sampler.speaker_kv_min_t", 0.9f);
    }
    if (m.layout_version() < 3) {
        m.upgrade_str(p + "text.backbone", "modernbert");
        m.upgrade_str(p + "tokenizer.model", "unigram");
    }
    if (m.layout_version() < 4 || (m.layout_version() == 4 && !m.has(p + "pad_last_patch"))) {
        m.upgrade_bool(p + "pad_last_patch", false);
        m.upgrade_str(p + "text.normalizer", "v4");
        m.upgrade_bool(p + "text.tags", false);
        m.upgrade_bool(p + "duration.null_caption", true);
        m.upgrade_i32_array(p + "duration.scope_open_ids", {});
        m.upgrade_i32_array(p + "duration.scope_close_ids", {});
        m.upgrade_bool(p + "duration.bracket_units", false);
        const bool caption = m.boolean(p + "caption_condition"), rf = m.str(p + "flow") == "rf_velocity";
        if (caption) {
            m.upgrade_str(p + "caption.backbone", "text");
            m.upgrade_str(p + "caption.prefix", "");
        }
        m.upgrade_bool(p + "style_condition", false);
        m.upgrade_bool(p + "prefix_condition", false);
        if (rf) m.upgrade_bool(p + "sampler.joint_guidance", true);
        if (rf && caption) m.upgrade_f32(p + "sampler.cfg_min_t_caption", m.f32(p + "sampler.cfg_min_t"));
    }
    if (!m.has(p + "sref")) {
        m.upgrade_bool(p + "sref", false);
    }
}

/**
 * Layout 1 of a voice file, which releases from 0.7.0 wrote, holds one reference brought to the model's loudness, which
 * every model file of layout 1 gives as the runtime's -16 LUFS.
 */
void voice_upgrade(ModelFile & m) {
    const std::string p = "irodori-tts-voice.";
    m.upgrade_str(p + "source", "references");
    m.upgrade_f32_array(p + "references.seconds", {m.f32(p + "reference_seconds")});
    m.upgrade_i32_array(p + "references.sample_rates", {(int32_t) m.u32(p + "reference_sample_rate")});
    m.upgrade_bool(p + "normalized", true);
    m.upgrade_f32(p + "lufs", -16.0f);
}

}  // namespace

const Layout model_layout = {"irodori-tts", 5,
                             "convert it again with reference/irodori-tts/convert.py, or reference/irodori-tts-v5/convert.py for v5, "
                             "or download it again from its Hugging Face repository",
                             model_tensors, upgrade};

Layout voice_layout(const ModelFile & model) {
    return {kVoiceArchitecture, kVoiceLayout, "make it again from its WAVE files with speech voice MODEL REFERENCE.wav... VOICE.gguf",
            [&model](const ModelFile & m) {
                const std::string p = "irodori-tts-voice.";
                if (m.one_of(p + "source", {"references", "embedding"}) == "embedding") {
                    // An embedding is learned against one model's DiT and duration predictor, which no other model shares.
                    const std::string made = m.str(p + "model"), own = model.str("general.source.url");
                    if (made != own) {
                        throw Error(Fault::InvalidArgument, m.path() + " was made of an embedding for the model " + made + ", and " +
                                                                model.str("general.name") + " is " + own +
                                                                "; make the voice again from an embedding learned against this model");
                    }
                    return std::vector<TensorSpec>{{"speaker", {model.size("irodori-tts.speaker.dim"), m.width("speaker", 1)}, kF32}};
                }
                const std::string codec = m.str(p + "codec_sha256"), own = model.str("irodori-tts.codec.sha256");
                require(codec.size() == 64, m, "irodori-tts-voice.codec_sha256 is not a SHA-256 in hexadecimal");
                if (codec != own) {
                    throw Error(Fault::InvalidArgument, m.path() + " was made with the codec of SHA-256 " + codec + ", and " + model.str("general.name") +
                                                            " has the codec " + own + "; make the voice again from its WAVE files with this model");
                }
                const std::vector<float> seconds = m.f32_array(p + "references.seconds");
                const std::vector<int32_t> rates = m.i32_array(p + "references.sample_rates");
                require(!seconds.empty() && seconds.size() == rates.size(), m, "the voice file does not give each of its recordings a length and a rate");
                for (size_t i = 0; i < seconds.size(); i++) {
                    require(seconds[i] > 0 && rates[i] > 0, m, "the voice file gives a recording no length or no rate");
                }
                if (m.boolean(p + "normalized")) m.f32(p + "lufs");
                m.one_of(p + "device_kind", {"cpu", "gpu", "igpu"});
                return std::vector<TensorSpec>{{"latent", {model.size("irodori-tts.latent_dim"), m.width("latent", 1)}, kF32}};
            },
            voice_upgrade};
}

}  // namespace irodori
