"""Converts a pinned official Irodori-TTS checkpoint, v4.1-Small-MF, v4.1-Small or v4-Large, with its codec to the one
GGUF file the C++ port reads.

usage: uv run python convert.py <large|mf|rf> <out dir>

Writes the model's file, named under GGUF's naming convention from its identity and the parameters of its tensors, in
the layout parts.py and reference/irodori-tts-v5/convert.py share: the tokenizer, the text backbone (ModernBERT-ja, or
T5Gemma 2's text encoder in v4-Large) and the projectors that make the text and the caption conditions from it, the
speaker encoder, the duration predictor with the null speaker of a request without a reference, the DiT with the
caption's keys and values, and Semantic-DACVAE-Japanese-32dim, the codec, with every constant the C++ reads, the hash
of the codec's tensors, which voice files carry, and the model's identity in the GGUF specification's general keys.
The keys of what v4 lacks (the style caption, the preceding audio, the duration predictor's tags) say it lacks them.
"""

import argparse
import dataclasses
import inspect
import json
import os

import numpy as np
import yaml
from gguf import GGUFValueType
from irodori_tts import inference_runtime
from irodori_tts.model import precompute_freqs_cis
from safetensors import safe_open
from transformers.models.t5gemma2.modeling_t5gemma2 import sliding_window_mask_function

import parts
from parts import BASE_LAYOUT, P, RELEASES, SREF_LAYOUT
from pins import CODEC, MODELS, snapshot

# The parts of each model's name under GGUF's naming convention (ggml's docs/gguf.md) besides the size. The names' word
# for the size, Small or Large, gives way to a size label counted from the parameters of the file's tensors, since the
# convention's size label is a number; MF is v4.1-Small distilled with MeanFlow.
NAMES = {"large": {"basename": "Irodori-TTS", "finetune": None, "version": "v4"},
         "mf": {"basename": "Irodori-TTS", "finetune": "MF", "version": "v4.1"},
         "rf": {"basename": "Irodori-TTS", "finetune": None, "version": "v4.1"}}
# The bounds of OpenAI's speed, which Irodori-TTS-Server takes and divides the length by
# (Aratako/Irodori-TTS-Server@61012c760f22f7b4a6c21c5c5f8f9e148120b6f9, src/irodori_openai_tts/app.py).
MIN_SPEED, MAX_SPEED = 0.25, 4.0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("out_dir")
    parts.add_sref_args(parser)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pin = MODELS[args.model]
    model_dir = args.model_dir if args.model_dir is not None else snapshot(pin)
    checkpoint = safe_open(os.path.join(model_dir, "model.safetensors"), "np")
    config = json.loads(checkpoint.metadata()["config_json"])
    text_config = json.loads(checkpoint.metadata()["text_encoder_config_json"])
    assert config["text_encoder_type"] == "pretrained" and text_config["model_type"] in ("modernbert", "t5gemma2")
    gemma = text_config["model_type"] == "t5gemma2"
    if gemma:
        # T5Gemma 2's text encoder; the runtime drops its decoder and vision tower, which the checkpoint does not hold.
        eoi_id = int(text_config["encoder"]["eoi_token_index"])
        text_config = text_config["encoder"]["text_config"]
    assert config["pretrained_projector_type"] == "residual_mlp" and config["latent_patch_size"] == 1
    card = yaml.safe_load(open(os.path.join(model_dir, "README.md"), encoding="utf-8").read().split("---\n")[1])
    sref = parts.load_sref(args.sref_decoder, args.sref_gmm, config["speaker_dim"])
    codec_dir = args.codec_dir if args.codec_dir is not None else snapshot(CODEC)
    codec, sha256 = parts.load_codec(os.path.join(codec_dir, "weights.pth"), config["latent_dim"])

    # The official runtime's defaults: SamplingRequest's, and the steps synthesize() takes when a request names none.
    defaults = {f.name: f.default for f in dataclasses.fields(inference_runtime.SamplingRequest)}
    meanflow = config.get("flow_parameterization", "rf_velocity") == "meanflow"
    assert "num_steps = (4 if is_meanflow else 40) if req.num_steps is None" in inspect.getsource(inference_runtime)
    default_steps = 4 if meanflow else 40
    # The time below which the speaker's keys and values are no longer scaled, when a request scales them and names none.
    assert "0.9 if req.speaker_kv_min_t is None else float(req.speaker_kv_min_t)" in inspect.getsource(inference_runtime)
    speaker_kv_min_t = 0.9

    layout = SREF_LAYOUT if sref is not None else BASE_LAYOUT
    out = parts.Writer(checkpoint)
    w = out.w
    w.add_uint32("speech.layout", layout)
    w.add_string("speech.requires", RELEASES[layout])
    w.add_string("speech.task", "synthesis")
    w.add_uint32("speech.sample_rate", int(codec.sample_rate))
    # Irodori-TTS takes no language with a request; a request's language is only checked against the model's.
    w.add_string("speech.language_use", "checked")

    w.add_string(P + "flow", "meanflow" if meanflow else "rf_velocity")
    w.add_uint32(P + "latent_dim", int(config["latent_dim"]))
    w.add_float32(P + "norm_eps", float(config["norm_eps"]))
    # The RoPE base of the speaker encoder and the DiT, which both call precompute_freqs_cis() without one.
    w.add_float32(P + "rope_theta", float(inspect.signature(precompute_freqs_cis).parameters["theta"].default))
    # v4's patch_sequence_with_mask() leaves out the frames after the last whole patch.
    w.add_bool(P + "pad_last_patch", False)

    w.add_string(P + "text.backbone", "t5gemma2" if gemma else "modernbert")
    w.add_uint32(P + "text.hidden_size", int(text_config["hidden_size"]))
    w.add_uint32(P + "text.num_heads", int(text_config["num_attention_heads"]))
    w.add_uint32(P + "text.num_layers", int(text_config["num_hidden_layers"]))
    out.array(P + "text.layer_global", [int(t == "full_attention") for t in text_config["layer_types"]], GGUFValueType.INT32)
    w.add_float32(P + "text.rope_theta_global", float(text_config["rope_parameters"]["full_attention"]["rope_theta"]))
    w.add_float32(P + "text.rope_theta_local", float(text_config["rope_parameters"]["sliding_attention"]["rope_theta"]))
    if gemma:
        assert text_config["hidden_activation"] == "gelu_pytorch_tanh" and not text_config["attention_bias"]
        assert text_config["attn_logit_softcapping"] is None and text_config["final_logit_softcapping"] is None
        assert text_config["rope_parameters"]["full_attention"]["rope_type"] == "linear"
        assert text_config["rope_parameters"]["sliding_attention"]["rope_type"] == "default"
        w.add_float32(P + "text.norm_eps", float(text_config["rms_norm_eps"]))
        w.add_uint32(P + "text.num_kv_heads", int(text_config["num_key_value_heads"]))
        w.add_uint32(P + "text.head_dim", int(text_config["head_dim"]))
        # A full layer's RoPE divides the positions by this factor (transformers' "linear" RoPE).
        w.add_float32(P + "text.rope_scale_global", float(text_config["rope_parameters"]["full_attention"]["factor"]))
        # The attention scales its scores by query_pre_attn_scalar ** -0.5.
        w.add_float32(P + "text.query_pre_attn_scalar", float(text_config["query_pre_attn_scalar"]))
        # How far before and after itself a token attends in a sliding layer, as T5Gemma 2's
        # sliding_window_mask_function(is_causal=False) lets it: a distance q - k below (window + 1) // 2 before, and
        # k - q below window // 2 + 1 after.
        inner = sliding_window_mask_function(int(text_config["sliding_window"]), is_causal=False)
        span = range(-4 * int(text_config["sliding_window"]), 4 * int(text_config["sliding_window"]))
        w.add_uint32(P + "text.window_before", max(q for q in span if inner(0, 0, q, 0)))
        w.add_uint32(P + "text.window_after", max(k for k in span if inner(0, 0, 0, k)))
        w.add_uint32(P + "text.eoi_id", eoi_id)
    else:
        parts.write_modernbert_keys(out, text_config)
    w.add_uint32(P + "text.dim", int(config["text_dim"]))
    w.add_uint32(P + "text.max_tokens", int(config["max_text_len"]))
    # v4's normalize_text(), which knows no annotation tags.
    w.add_string(P + "text.normalizer", "v4")
    w.add_bool(P + "text.tags", False)

    w.add_uint32(P + "speaker.dim", int(config["speaker_dim"]))
    w.add_uint32(P + "speaker.num_layers", int(config["speaker_layers"]))
    w.add_uint32(P + "speaker.num_heads", int(config["speaker_heads"]))
    w.add_uint32(P + "speaker.patch_size", int(config["speaker_patch_size"]))
    assert config["duration_architecture"] == "token_sum_dual_adarn_zero_no_aux"
    w.add_uint32(P + "duration.num_layers", int(config["duration_layers"]))
    # The predictor's speaker when a request has no reference (the runtime's no_ref), which a checkpoint of a speaker
    # condition holds.
    null_speaker = "duration_predictor.null_speaker" in checkpoint.keys()
    w.add_bool(P + "duration.null_speaker", null_speaker)
    # v4's caption modulation has a bias and a learned null caption in place of a request's missing one; it predicts
    # each token's frames and knows no tags.
    w.add_bool(P + "duration.null_caption", True)
    out.array(P + "duration.scope_open_ids", [], GGUFValueType.INT32)
    out.array(P + "duration.scope_close_ids", [], GGUFValueType.INT32)
    w.add_bool(P + "duration.bracket_units", False)
    # The caption condition: the shared text backbone with the caption's own projector and norm, which the DiT attends to
    # after the speaker and the duration predictor takes as the mean of its tokens. The width is the one
    # ModelConfig.caption_dim_resolved gives, which the duration predictor's caption modulation takes whether or not the
    # file holds the caption's encoder.
    caption = bool(config["use_caption_condition"])
    caption_dim = int(config["text_dim"] if config.get("caption_dim") is None else config["caption_dim"])
    w.add_uint32(P + "caption.dim", caption_dim)
    w.add_bool(P + "caption_condition", caption)
    if caption:
        # The caption shares the text's tokenizer, <s> and backbone, so it needs no tokenizer or encoder of its own, and
        # is tokenized as it is.
        assert config["caption_tokenizer_repo"] in (None, config["text_tokenizer_repo"])
        assert config["caption_add_bos"] in (None, config["text_add_bos"]) and config["text_add_bos"]
        assert config["duration_caption_fusion"] == "adarn_zero" and config["duration_caption_pooling"] == "masked_mean"
        w.add_uint32(P + "caption.max_tokens", int(config["max_caption_len"]))
        w.add_string(P + "caption.backbone", "text")
        w.add_string(P + "caption.prefix", "")
    w.add_bool(P + "style_condition", False)
    w.add_bool(P + "prefix_condition", False)
    w.add_uint32(P + "dit.dim", int(config["model_dim"]))
    w.add_uint32(P + "dit.num_layers", int(config["num_layers"]))
    w.add_uint32(P + "dit.num_heads", int(config["num_heads"]))
    w.add_uint32(P + "dit.timestep_dim", int(config["timestep_embed_dim"]))

    # RF's guidance against a branch without the text, one without the speaker and one without the caption while t is in
    # its range, which v4 shares among them, its joint guidance, and the time at which a request's scaling of the
    # speaker's keys and values ends; MeanFlow folded the guidance into its training and takes none.
    w.add_uint32(P + "sampler.default_steps", default_steps)
    if not meanflow:
        w.add_float32(P + "sampler.cfg_text", float(defaults["cfg_scale_text"]))
        w.add_float32(P + "sampler.cfg_speaker", float(defaults["cfg_scale_speaker"]))
        w.add_float32(P + "sampler.cfg_min_t", float(defaults["cfg_min_t"]))
        w.add_float32(P + "sampler.cfg_max_t", float(defaults["cfg_max_t"]))
        w.add_float32(P + "sampler.speaker_kv_min_t", speaker_kv_min_t)
        w.add_bool(P + "sampler.joint_guidance", True)
        if caption:
            w.add_float32(P + "sampler.cfg_caption", float(defaults["cfg_scale_caption"]))
            w.add_float32(P + "sampler.cfg_min_t_caption", float(defaults["cfg_min_t"]))
    w.add_float32(P + "length.min_seconds", float(defaults["min_seconds"]))
    w.add_float32(P + "length.max_seconds", float(defaults["max_seconds"]))
    w.add_float32(P + "length.min_speed", MIN_SPEED)
    w.add_float32(P + "length.max_speed", MAX_SPEED)
    w.add_float32(P + "reference.max_seconds", float(config["ref_max_seconds"]))
    w.add_float32(P + "reference.lufs", float(defaults["ref_normalize_db"]))
    w.add_uint32(P + "tail.window", int(defaults["tail_window_size"]))
    w.add_float32(P + "tail.std_threshold", float(defaults["tail_std_threshold"]))
    w.add_float32(P + "tail.mean_threshold", float(defaults["tail_mean_threshold"]))
    parts.write_sref_keys(out, sref)

    parts.write_tokenizer(out, os.path.join(model_dir, "tokenizer"))

    b = "pretrained_text_backbone.backbone."
    if gemma:
        def gemma_norm(key):
            """A Gemma RMS norm's weight w, by which it multiplies as 1 + w; stored as 1 + w, the float32 sum it computes."""
            return np.float32(1.0) + out.tensor(key)

        out.add("text.embd", out.tensor(b + "embed_tokens.weight"))
        out.add("text.embd_eoi", out.tensor(b + "embed_tokens.eoi_embedding"))
        for i in range(int(text_config["num_hidden_layers"])):
            a, o = f"{b}layers.{i}.", f"text.blk.{i}."
            out.add(o + "attn_norm", gemma_norm(a + "pre_self_attn_layernorm.weight"))
            for x in ("q", "k", "v"):
                out.add(o + f"attn_{x}", out.tensor(a + f"self_attn.{x}_proj.weight"))
            out.add(o + "attn_q_norm", gemma_norm(a + "self_attn.q_norm.weight"))
            out.add(o + "attn_k_norm", gemma_norm(a + "self_attn.k_norm.weight"))
            out.add(o + "attn_out", out.tensor(a + "self_attn.o_proj.weight"))
            out.add(o + "attn_post_norm", gemma_norm(a + "post_self_attn_layernorm.weight"))
            out.add(o + "ffn_norm", gemma_norm(a + "pre_feedforward_layernorm.weight"))
            out.add(o + "ffn_gate", out.tensor(a + "mlp.gate_proj.weight"))
            out.add(o + "ffn_up", out.tensor(a + "mlp.up_proj.weight"))
            out.add(o + "ffn_down", out.tensor(a + "mlp.down_proj.weight"))
            out.add(o + "ffn_post_norm", gemma_norm(a + "post_feedforward_layernorm.weight"))
        out.add("text.final_norm", gemma_norm(b + "norm.weight"))
    else:
        parts.write_modernbert(out, b, "text.", text_config)

    parts.write_projector(out, "text_encoder.", "text.proj")
    out.add("text.norm", out.tensor("text_norm.weight"))
    if caption:
        parts.write_projector(out, "caption_encoder.", "caption.proj")
        out.add("caption.norm", out.tensor("caption_norm.weight"))

    # The speaker encoder: a pre-norm transformer on the reference latent in patches of four frames.
    parts.write_latent_encoder(out, "speaker_encoder.", "speaker.", int(config["speaker_layers"]))
    out.add("speaker.norm", out.tensor("speaker_norm.weight"))

    # The duration predictor; without a caption its caption vector is the learned null one, and without a reference its
    # speaker vector.
    d = "duration_predictor."
    out.add("duration.in_proj.weight", out.tensor(d + "token_input_proj.weight"))
    out.add("duration.in_proj.bias", out.tensor(d + "token_input_proj.bias"))
    for i in range(int(config["duration_layers"])):
        a, o = f"{d}token_blocks.{i}.", f"duration.blk.{i}."
        out.add(o + "norm", out.tensor(a + "norm.weight"))
        out.add(o + "mod.weight", out.tensor(a + "modulation.weight"))
        out.add(o + "mod.bias", out.tensor(a + "modulation.bias"))
        out.add(o + "caption_mod.weight", out.tensor(a + "caption_modulation.weight"))
        out.add(o + "caption_mod.bias", out.tensor(a + "caption_modulation.bias"))
        parts.write_swiglu(out, a + "mlp.", o)
    out.add("duration.out_norm", out.tensor(d + "token_out_norm.weight"))
    out.add("duration.out_proj.weight", out.tensor(d + "token_out_proj.weight"))
    out.add("duration.out_proj.bias", out.tensor(d + "token_out_proj.bias"))
    out.add("duration.null_caption", out.tensor(d + "null_caption"))
    if null_speaker:
        out.add("duration.null_speaker", out.tensor(d + "null_speaker"))

    # The DiT.
    for i, layer in enumerate((0, 2, 4)):
        out.add(f"dit.cond.{i}", out.tensor(f"cond_module.{layer}.weight"))
        if meanflow:
            out.add(f"dit.delta_cond.{i}", out.tensor(f"delta_cond_module.{layer}.weight"))
    out.add("dit.in_proj.weight", out.tensor("in_proj.weight"))
    out.add("dit.in_proj.bias", out.tensor("in_proj.bias"))
    for i in range(int(config["num_layers"])):
        a, o = f"blocks.{i}.", f"dit.blk.{i}."
        for x in ("q", "k", "v", "o"):
            out.add(o + f"attn_{x}", out.tensor(a + f"attention.w{x}.weight"))
        out.add(o + "attn_gate", out.tensor(a + "attention.gate.weight"))
        for x in ("k", "v"):
            out.add(o + f"attn_{x}_text", out.tensor(a + f"attention.w{x}_text.weight"))
            out.add(o + f"attn_{x}_speaker", out.tensor(a + f"attention.w{x}_speaker.weight"))
            if caption:
                out.add(o + f"attn_{x}_caption", out.tensor(a + f"attention.w{x}_caption.weight"))
        out.add(o + "q_norm", out.tensor(a + "attention.q_norm.weight"))
        out.add(o + "k_norm", out.tensor(a + "attention.k_norm.weight"))
        parts.write_swiglu(out, a + "mlp.", o)
        for ada, name in (("attention_adaln", "attn_ada"), ("mlp_adaln", "ffn_ada")):
            for part in ("shift", "scale", "gate"):
                out.add(o + f"{name}.{part}.down", out.tensor(a + f"{ada}.{part}_down.weight"))
                out.add(o + f"{name}.{part}.up.weight", out.tensor(a + f"{ada}.{part}_up.weight"))
                out.add(o + f"{name}.{part}.up.bias", out.tensor(a + f"{ada}.{part}_up.bias"))
    out.add("dit.out_norm", out.tensor("out_norm.weight"))
    out.add("dit.out_proj.weight", out.tensor("out_proj.weight"))
    out.add("dit.out_proj.bias", out.tensor("out_proj.bias"))

    parts.write_codec(out, codec, sha256)
    out.check_converted()
    parts.write_sref_tensors(out, sref)
    path = parts.write_identity_and_save(out, pin, card, parts.sref_name_parts(NAMES[args.model], sref), args.out_dir)
    print("wrote", path, "with the codec", sha256)
