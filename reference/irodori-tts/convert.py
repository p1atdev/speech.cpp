"""Converts a pinned official Irodori-TTS checkpoint, v4.1-Small-MF, v4.1-Small or v4-Large, with its codec to the one
GGUF file the C++ port reads.

usage: uv run python convert.py <large|mf|rf> <out dir>

Writes the model's file, named under GGUF's naming convention from its identity and the parameters of its tensors, in
layout 4: the tokenizer, the text backbone (ModernBERT-ja, or T5Gemma 2's text encoder in v4-Large) and the
projectors that make the text and the caption conditions from it, the
speaker encoder, the duration predictor with the null speaker of a request without a reference, the DiT with the
caption's keys and values, Semantic-DACVAE-Japanese-32dim, the codec, and optionally the sref speaker bottleneck
decoder and GMM prior, with every constant the C++ reads, the hash of the codec's tensors, which voice files carry,
and the model's identity in the GGUF specification's general keys.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a Linear weight [out, in] is stored as is
(ne = [in, out]). Every tensor is written in float32; `speech quantize` makes the other weight types of the file, each
tensor in the type src/families/irodori-tts/layout.cpp gives it.

The codec's weight normalization is folded by the dacvae library itself (remove_weight_norm). Every convolution
weight is stored as numpy [k, out, in] (ne = [in, out, k]), so that tap k is a plain [in, out] matrix: the C++ side
runs a convolution as one matrix product per tap on channel-first activations. A transposed convolution's weight
[in, out, k] is stored the same way as [k, out, in]. A strided convolution of width 2s is stored as its two halves,
each [out, s * in] with the input channel fastest, so that it runs as two matrix products on the input cut into
frames of s samples.
"""

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import struct

import numpy as np
import torch
import yaml
from dacvae import DACVAE
from gguf import GGUFValueType, GGUFWriter, LlamaFileType, naming_convention, size_label
from irodori_tts import inference_runtime
from irodori_tts.model import precompute_freqs_cis
from safetensors import safe_open

from pins import CODEC, MODELS, snapshot

ARCH = "irodori-tts"
# Each layout this converter has written, with the first release of speech.cpp whose reader takes it; it writes the
# last.
RELEASES = {1: "0.7.0", 2: "0.8.0", 3: "0.8.7", 4: "0.12.1"}
LAYOUT = max(RELEASES)
# The SPDX identifier of each license a model card names.
LICENSES = {"mit": "MIT", "gemma": "gemma"}
# The parts of each model's name under GGUF's naming convention (ggml's docs/gguf.md) besides the size. The names' word
# for the size, Small or Large, gives way to a size label counted from the parameters of the file's tensors, since the
# convention's size label is a number; MF is v4.1-Small distilled with MeanFlow.
NAMES = {"large": {"basename": "Irodori-TTS", "finetune": None, "version": "v4"},
         "mf": {"basename": "Irodori-TTS", "finetune": "MF", "version": "v4.1"},
         "rf": {"basename": "Irodori-TTS", "finetune": None, "version": "v4.1"}}
# The bounds of OpenAI's speed, which Irodori-TTS-Server takes and divides the length by
# (Aratako/Irodori-TTS-Server@61012c760f22f7b4a6c21c5c5f8f9e148120b6f9, src/irodori_openai_tts/app.py).
MIN_SPEED, MAX_SPEED = 0.25, 4.0

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(MODELS))
parser.add_argument("out_dir")
parser.add_argument("--model-dir", default=None, help="Optional local Hugging Face model directory")
parser.add_argument("--codec-dir", default=None, help="Optional local DACVAE codec directory")
parser.add_argument("--sref-decoder", default=None, help="Optional sref CanonicalSpeakerBottleneck checkpoint (.pt)")
parser.add_argument("--sref-prior", default=None, help="Optional sref F0BalancedGMMPrior archive (.npz)")
args = parser.parse_args()
if bool(args.sref_decoder) != bool(args.sref_prior):
    parser.error("--sref-decoder and --sref-prior must be passed together")
has_sref = bool(args.sref_decoder)
os.makedirs(args.out_dir, exist_ok=True)

pin = MODELS[args.model]
model_dir = args.model_dir if args.model_dir is not None else snapshot(pin)
checkpoint = safe_open(os.path.join(model_dir, "model.safetensors"), "np")
config = json.loads(checkpoint.metadata()["config_json"])
text_config = json.loads(checkpoint.metadata()["text_encoder_config_json"])
assert config["text_encoder_type"] == "pretrained" and text_config["model_type"] in ("modernbert", "t5gemma2")
gemma = text_config["model_type"] == "t5gemma2"
if gemma:
    from transformers.models.t5gemma2.modeling_t5gemma2 import sliding_window_mask_function

    # T5Gemma 2's text encoder; the runtime drops its decoder and vision tower, which the checkpoint does not hold.
    eoi_id = int(text_config["encoder"]["eoi_token_index"])
    text_config = text_config["encoder"]["text_config"]
assert config["pretrained_projector_type"] == "residual_mlp" and config["latent_patch_size"] == 1
readme_path = os.path.join(model_dir, "README.md")
if os.path.isfile(readme_path):
    card = yaml.safe_load(open(readme_path, encoding="utf-8").read().split("---\n")[1])
elif args.model_dir is not None:
    card = {"license": "gemma" if gemma else "mit", "language": ["ja"]}
else:
    raise FileNotFoundError(readme_path)

codec_dir = args.codec_dir if args.codec_dir is not None else snapshot(CODEC)
codec = DACVAE.load(os.path.join(codec_dir, "weights.pth")).eval()
encoder_rates = [int(r) for r in codec.encoder_rates]
decoder_rates = [int(r) for r in codec.decoder_rates]
assert int(codec.hop_length) == int(np.prod(encoder_rates))
assert int(codec.quantizer.codebook_dim) == int(config["latent_dim"]), "the model's latent is not the codec's"


def codec_sha256(model):
    """SHA-256 over the official codec's tensors as DACVAE.load() gives them, before the weight normalization is folded:
    for each in ascending order of its name, the name in UTF-8, a 0 byte, the number of dimensions as a little-endian
    u32, each dimension as a little-endian u64, and the values as little-endian float32 in row-major order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        values = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype="<f4")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(struct.pack("<I", values.ndim) + struct.pack(f"<{values.ndim}Q", *values.shape))
        digest.update(values.tobytes())
    return digest.hexdigest()


sha256 = codec_sha256(codec)
for module in codec.modules():
    try:
        torch.nn.utils.remove_weight_norm(module)
    except ValueError:
        pass

# The official runtime's defaults: SamplingRequest's, and the steps synthesize() takes when a request names none.
defaults = {f.name: f.default for f in dataclasses.fields(inference_runtime.SamplingRequest)}
meanflow = config.get("flow_parameterization", "rf_velocity") == "meanflow"
assert "num_steps = (4 if is_meanflow else 40) if req.num_steps is None" in inspect.getsource(inference_runtime)
default_steps = 4 if meanflow else 40
# The time below which the speaker's keys and values are no longer scaled, when a request scales them and names none.
assert "0.9 if req.speaker_kv_min_t is None else float(req.speaker_kv_min_t)" in inspect.getsource(inference_runtime)
speaker_kv_min_t = 0.9

w = GGUFWriter(None, ARCH)


def add_array(key, values, element):
    """An array with its element type given, not inferred from its first value."""
    w.add_key_value(key, list(values), GGUFValueType.ARRAY, sub_type=element)


w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "synthesis")
w.add_uint32("speech.sample_rate", int(codec.sample_rate))
# Irodori-TTS takes no language with a request; a request's language is only checked against the model's.
w.add_string("speech.language_use", "checked")

p = f"{ARCH}."
w.add_string(p + "flow", "meanflow" if meanflow else "rf_velocity")
w.add_uint32(p + "latent_dim", int(config["latent_dim"]))
w.add_float32(p + "norm_eps", float(config["norm_eps"]))
# The RoPE base of the speaker encoder and the DiT, which both call precompute_freqs_cis() without one.
w.add_float32(p + "rope_theta", float(inspect.signature(precompute_freqs_cis).parameters["theta"].default))

w.add_string(p + "text.backbone", "t5gemma2" if gemma else "modernbert")
w.add_uint32(p + "text.hidden_size", int(text_config["hidden_size"]))
w.add_uint32(p + "text.num_heads", int(text_config["num_attention_heads"]))
w.add_uint32(p + "text.num_layers", int(text_config["num_hidden_layers"]))
add_array(p + "text.layer_global", [int(t == "full_attention") for t in text_config["layer_types"]], GGUFValueType.INT32)
w.add_float32(p + "text.rope_theta_global", float(text_config["rope_parameters"]["full_attention"]["rope_theta"]))
w.add_float32(p + "text.rope_theta_local", float(text_config["rope_parameters"]["sliding_attention"]["rope_theta"]))
if gemma:
    assert text_config["hidden_activation"] == "gelu_pytorch_tanh" and not text_config["attention_bias"]
    assert text_config["attn_logit_softcapping"] is None and text_config["final_logit_softcapping"] is None
    assert text_config["rope_parameters"]["full_attention"]["rope_type"] == "linear"
    assert text_config["rope_parameters"]["sliding_attention"]["rope_type"] == "default"
    w.add_float32(p + "text.norm_eps", float(text_config["rms_norm_eps"]))
    w.add_uint32(p + "text.num_kv_heads", int(text_config["num_key_value_heads"]))
    w.add_uint32(p + "text.head_dim", int(text_config["head_dim"]))
    # A full layer's RoPE divides the positions by this factor (transformers' "linear" RoPE).
    w.add_float32(p + "text.rope_scale_global", float(text_config["rope_parameters"]["full_attention"]["factor"]))
    # The attention scales its scores by query_pre_attn_scalar ** -0.5.
    w.add_float32(p + "text.query_pre_attn_scalar", float(text_config["query_pre_attn_scalar"]))
    # How far before and after itself a token attends in a sliding layer, as T5Gemma 2's
    # sliding_window_mask_function(is_causal=False) lets it: a distance q - k below (window + 1) // 2 before, and
    # k - q below window // 2 + 1 after.
    inner = sliding_window_mask_function(int(text_config["sliding_window"]), is_causal=False)
    span = range(-4 * int(text_config["sliding_window"]), 4 * int(text_config["sliding_window"]))
    w.add_uint32(p + "text.window_before", max(q for q in span if inner(0, 0, q, 0)))
    w.add_uint32(p + "text.window_after", max(k for k in span if inner(0, 0, 0, k)))
    w.add_uint32(p + "text.eoi_id", eoi_id)
else:
    assert text_config["hidden_activation"] == "gelu" and not text_config["norm_bias"]
    assert not text_config["attention_bias"] and not text_config["mlp_bias"]
    w.add_float32(p + "text.norm_eps", float(text_config["norm_eps"]))
    # A local layer attends to the tokens at most local_attention / 2 away on either side.
    w.add_uint32(p + "text.window", int(text_config["local_attention"]) // 2)
w.add_uint32(p + "text.dim", int(config["text_dim"]))
w.add_uint32(p + "text.max_tokens", int(config["max_text_len"]))

w.add_uint32(p + "speaker.dim", int(config["speaker_dim"]))
w.add_uint32(p + "speaker.num_layers", int(config["speaker_layers"]))
w.add_uint32(p + "speaker.num_heads", int(config["speaker_heads"]))
w.add_uint32(p + "speaker.patch_size", int(config["speaker_patch_size"]))
assert config["duration_architecture"] == "token_sum_dual_adarn_zero_no_aux"
w.add_uint32(p + "duration.num_layers", int(config["duration_layers"]))
# The predictor's speaker when a request has no reference (the runtime's no_ref), which a checkpoint of a speaker
# condition holds.
null_speaker = "duration_predictor.null_speaker" in checkpoint.keys()
w.add_bool(p + "duration.null_speaker", null_speaker)
# The caption condition: the shared text backbone with the caption's own projector and norm, which the DiT attends to
# after the speaker and the duration predictor takes as the mean of its tokens. The width is the one
# ModelConfig.caption_dim_resolved gives, which the duration predictor's caption modulation takes whether or not the
# file holds the caption's encoder.
caption = bool(config["use_caption_condition"])
caption_dim = int(config["text_dim"] if config.get("caption_dim") is None else config["caption_dim"])
w.add_uint32(p + "caption.dim", caption_dim)
w.add_bool(p + "caption_condition", caption)
if caption:
    # The caption shares the text's tokenizer, <s> and backbone, so it needs no tokenizer or encoder of its own.
    assert config["caption_tokenizer_repo"] in (None, config["text_tokenizer_repo"])
    assert config["caption_add_bos"] in (None, config["text_add_bos"]) and config["text_add_bos"]
    assert config["duration_caption_fusion"] == "adarn_zero" and config["duration_caption_pooling"] == "masked_mean"
    w.add_uint32(p + "caption.max_tokens", int(config["max_caption_len"]))
w.add_uint32(p + "dit.dim", int(config["model_dim"]))
w.add_uint32(p + "dit.num_layers", int(config["num_layers"]))
w.add_uint32(p + "dit.num_heads", int(config["num_heads"]))
w.add_uint32(p + "dit.timestep_dim", int(config["timestep_embed_dim"]))

# RF's guidance against a branch without the text, one without the speaker and one without the caption while t is in
# its range, and the time at which a request's scaling of the speaker's keys and values ends; MeanFlow folded the
# guidance into its training and takes none.
w.add_uint32(p + "sampler.default_steps", default_steps)
if not meanflow:
    w.add_float32(p + "sampler.cfg_text", float(defaults["cfg_scale_text"]))
    w.add_float32(p + "sampler.cfg_speaker", float(defaults["cfg_scale_speaker"]))
    w.add_float32(p + "sampler.cfg_min_t", float(defaults["cfg_min_t"]))
    w.add_float32(p + "sampler.cfg_max_t", float(defaults["cfg_max_t"]))
    w.add_float32(p + "sampler.speaker_kv_min_t", speaker_kv_min_t)
    if caption:
        w.add_float32(p + "sampler.cfg_caption", float(defaults["cfg_scale_caption"]))
w.add_float32(p + "length.min_seconds", float(defaults["min_seconds"]))
w.add_float32(p + "length.max_seconds", float(defaults["max_seconds"]))
w.add_float32(p + "length.min_speed", MIN_SPEED)
w.add_float32(p + "length.max_speed", MAX_SPEED)
w.add_float32(p + "reference.max_seconds", float(config["ref_max_seconds"]))
w.add_float32(p + "reference.lufs", float(defaults["ref_normalize_db"]))
w.add_uint32(p + "tail.window", int(defaults["tail_window_size"]))
w.add_float32(p + "tail.std_threshold", float(defaults["tail_std_threshold"]))
w.add_float32(p + "tail.mean_threshold", float(defaults["tail_mean_threshold"]))

# The SentencePiece tokenizer: ModernBERT-ja's Unigram model, with its scores in float64 as tokenizer.json has them,
# since the Viterbi path compares their sums, or Gemma's BPE model, with its merges in the order of their rank, each as
# the ids of its two pieces.
tokenizer = json.load(open(os.path.join(model_dir, "tokenizer", "tokenizer.json"), encoding="utf-8"))
model = tokenizer["model"]
if model["type"] == "BPE":
    assert model["byte_fallback"] and model["fuse_unk"] and not model["ignore_merges"] and model["dropout"] is None
    assert model["continuing_subword_prefix"] is None and model["end_of_word_suffix"] is None
    # The normalizer turns every space into "▁" before the pre-tokenizer splits at spaces, so the text is one word.
    assert tokenizer["normalizer"] == {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
    assert tokenizer["pre_tokenizer"] == {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}
    tokens = [None] * len(model["vocab"])
    for piece, i in model["vocab"].items():
        tokens[i] = piece
    vocab = model["vocab"]
    merges = [merge.split(" ") if isinstance(merge, str) else merge for merge in model["merges"]]
    assert all(a + b in vocab for a, b in merges)
else:
    assert model["type"] == "Unigram" and model["byte_fallback"] and tokenizer["normalizer"] is None
    assert tokenizer["pre_tokenizer"] == {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never", "split": False}
    tokens = [piece for piece, _ in model["vocab"]]
for added in tokenizer["added_tokens"]:
    assert tokens[added["id"]] == added["content"] and not added["normalized"]
    assert not (added["lstrip"] or added["rstrip"] or added["single_word"])
tokenizer_config = json.load(open(os.path.join(model_dir, "tokenizer", "tokenizer_config.json"), encoding="utf-8"))
w.add_string(p + "tokenizer.model", "bpe" if model["type"] == "BPE" else "unigram")
add_array(p + "tokenizer.tokens", tokens, GGUFValueType.STRING)
if model["type"] == "BPE":
    add_array(p + "tokenizer.merges_left", [vocab[a] for a, _ in merges], GGUFValueType.INT32)
    add_array(p + "tokenizer.merges_right", [vocab[b] for _, b in merges], GGUFValueType.INT32)
else:
    add_array(p + "tokenizer.scores", [float(score) for _, score in model["vocab"]], GGUFValueType.FLOAT64)
add_array(p + "tokenizer.added_ids", [int(added["id"]) for added in tokenizer["added_tokens"]], GGUFValueType.INT32)
w.add_uint32(p + "tokenizer.bos_id", tokens.index(tokenizer_config["bos_token"]))
w.add_uint32(p + "tokenizer.unknown_id", tokens.index(model["unk_token"]) if model["type"] == "BPE" else int(model["unk_id"]))

w.add_uint32(p + "codec.hop_length", int(codec.hop_length))
add_array(p + "codec.encoder_rates", encoder_rates, GGUFValueType.INT32)
add_array(p + "codec.decoder_rates", decoder_rates, GGUFValueType.INT32)
w.add_string(p + "codec.sha256", sha256)

w.add_bool(p + "sref", has_sref)
if has_sref:
    sref_ckpt = torch.load(args.sref_decoder, map_location="cpu", weights_only=False)
    sref_cfg = sref_ckpt["config"]
    sref_state = sref_ckpt["state_dict"]
    assert int(sref_cfg["speaker_dim"]) == int(config["speaker_dim"]), (
        f"sref speaker_dim {sref_cfg['speaker_dim']} != model speaker_dim {config['speaker_dim']}"
    )
    sref_speaker_dim = int(sref_cfg["speaker_dim"])
    sref_latent_dim = int(sref_cfg["latent_dim"])
    sref_num_tokens = int(sref_cfg["num_tokens"])
    sref_h1 = int(sref_cfg["hidden_dim_1"])
    sref_h2 = int(sref_cfg["hidden_dim_2"])
    assert sref_latent_dim > 0 and sref_num_tokens > 0 and sref_h1 > 0 and sref_h2 > 0
    sref_rms_cal = bool(sref_cfg.get("use_rms_calibration", True))

    expected_dec_shapes = {
        "mean_anchor": (sref_num_tokens, sref_speaker_dim),
        "fc1.weight": (sref_h1, sref_latent_dim),
        "fc1.bias": (sref_h1,),
        "ln1.weight": (sref_h1,),
        "ln1.bias": (sref_h1,),
        "fc2.weight": (sref_h2, sref_h1),
        "fc2.bias": (sref_h2,),
        "ln2.weight": (sref_h2,),
        "ln2.bias": (sref_h2,),
        "fc_out.weight": (sref_num_tokens * sref_speaker_dim, sref_h2),
        "fc_out.bias": (sref_num_tokens * sref_speaker_dim,),
    }
    for k, want_shape in expected_dec_shapes.items():
        assert k in sref_state, f"missing {k} in sref decoder state_dict"
        arr = sref_state[k].detach().cpu().float().numpy()
        assert arr.shape == want_shape, f"sref {k} shape {arr.shape} != {want_shape}"
        assert np.all(np.isfinite(arr)), f"sref {k} contains non-finite values"
    if sref_rms_cal:
        assert "rms_scale_logits" in sref_state, "missing rms_scale_logits in sref decoder state_dict"
        rms_logits = sref_state["rms_scale_logits"].detach().cpu().float().numpy()
        assert rms_logits.size == sref_num_tokens and rms_logits.shape in ((1, sref_num_tokens, 1), (sref_num_tokens,)), (
            f"unexpected rms_scale_logits shape {rms_logits.shape}"
        )
        assert np.all(np.isfinite(rms_logits)), "sref rms_scale_logits contains non-finite values"

    with np.load(args.sref_prior) as sref_prior_npz:
        sref_num_bands = int(sref_prior_npz["num_bands"])
        assert sref_num_bands > 0, f"sref_num_bands must be positive, got {sref_num_bands}"
        band_weights = [np.asarray(sref_prior_npz[f"weights_{b}"], dtype=np.float32) for b in range(sref_num_bands)]
        band_means = [np.asarray(sref_prior_npz[f"means_{b}"], dtype=np.float32) for b in range(sref_num_bands)]
        band_stds = [np.asarray(sref_prior_npz[f"stds_{b}"], dtype=np.float32) for b in range(sref_num_bands)]
    for b in range(sref_num_bands):
        assert band_weights[b].ndim == 1 and band_weights[b].shape[0] > 0, (
            f"invalid weights_{b} shape {band_weights[b].shape}"
        )
    sref_num_components = max(int(bw.shape[0]) for bw in band_weights)
    gmm_weights = np.zeros((sref_num_bands, sref_num_components), dtype=np.float32)
    gmm_means = np.zeros((sref_num_bands, sref_num_components, sref_latent_dim), dtype=np.float32)
    gmm_stds = np.zeros((sref_num_bands, sref_num_components, sref_latent_dim), dtype=np.float32)
    for b in range(sref_num_bands):
        nc = int(band_weights[b].shape[0])
        assert band_means[b].shape == (nc, sref_latent_dim) and band_stds[b].shape == (nc, sref_latent_dim)
        assert np.all(np.isfinite(band_weights[b])) and np.all(np.isfinite(band_means[b])) and np.all(np.isfinite(band_stds[b]))
        assert np.all(band_stds[b] >= 0.0), f"stds_{b} contains negative values"
        bw = band_weights[b].astype(np.float64)
        bw_sum = float(bw.sum())
        assert bw_sum > 0.0 and np.all(bw >= 0.0)
        gmm_weights[b, :nc] = (bw / bw_sum).astype(np.float32)
        gmm_means[b, :nc] = band_means[b]
        gmm_stds[b, :nc] = band_stds[b]

    w.add_uint32(p + "sref.latent_dim", sref_latent_dim)
    w.add_uint32(p + "sref.num_tokens", sref_num_tokens)
    w.add_uint32(p + "sref.hidden_dim_1", sref_h1)
    w.add_uint32(p + "sref.hidden_dim_2", sref_h2)
    w.add_bool(p + "sref.rms_calibration", sref_rms_cal)
    w.add_string(p + "sref.prior", "gmm")
    w.add_uint32(p + "sref.gmm.num_bands", sref_num_bands)
    w.add_uint32(p + "sref.gmm.num_components", sref_num_components)


# The checkpoint's tensors the file holds, every one of them by the end.
converted = set()


def tensor(key):
    converted.add(key)
    return checkpoint.get_tensor(key).astype(np.float32)


def add(out_name, data):
    w.add_tensor(out_name, np.ascontiguousarray(data, dtype=np.float32))


b = "pretrained_text_backbone.backbone."
if gemma:
    def gemma_norm(key):
        """A Gemma RMS norm's weight w, by which it multiplies as 1 + w; stored as 1 + w, the float32 sum it computes."""
        return np.float32(1.0) + tensor(key)

    add("text.embd", tensor(b + "embed_tokens.weight"))
    add("text.embd_eoi", tensor(b + "embed_tokens.eoi_embedding"))
    for i in range(int(text_config["num_hidden_layers"])):
        a, o = f"{b}layers.{i}.", f"text.blk.{i}."
        add(o + "attn_norm", gemma_norm(a + "pre_self_attn_layernorm.weight"))
        for x in ("q", "k", "v"):
            add(o + f"attn_{x}", tensor(a + f"self_attn.{x}_proj.weight"))
        add(o + "attn_q_norm", gemma_norm(a + "self_attn.q_norm.weight"))
        add(o + "attn_k_norm", gemma_norm(a + "self_attn.k_norm.weight"))
        add(o + "attn_out", tensor(a + "self_attn.o_proj.weight"))
        add(o + "attn_post_norm", gemma_norm(a + "post_self_attn_layernorm.weight"))
        add(o + "ffn_norm", gemma_norm(a + "pre_feedforward_layernorm.weight"))
        add(o + "ffn_gate", tensor(a + "mlp.gate_proj.weight"))
        add(o + "ffn_up", tensor(a + "mlp.up_proj.weight"))
        add(o + "ffn_down", tensor(a + "mlp.down_proj.weight"))
        add(o + "ffn_post_norm", gemma_norm(a + "post_feedforward_layernorm.weight"))
    add("text.final_norm", gemma_norm(b + "norm.weight"))
else:
    # ModernBERT-ja: the fused query, key and value projection is split, and so is the MLP's input projection
    # into the half that goes through GELU and the half that gates it.
    hidden = int(text_config["hidden_size"])
    inner = int(text_config["intermediate_size"])
    add("text.embd", tensor(b + "embeddings.tok_embeddings.weight"))
    add("text.embd_norm", tensor(b + "embeddings.norm.weight"))
    for i in range(int(text_config["num_hidden_layers"])):
        a, o = f"{b}layers.{i}.", f"text.blk.{i}."
        if i > 0:
            add(o + "attn_norm", tensor(a + "attn_norm.weight"))
        qkv = tensor(a + "attn.Wqkv.weight")
        add(o + "attn_q", qkv[:hidden])
        add(o + "attn_k", qkv[hidden : 2 * hidden])
        add(o + "attn_v", qkv[2 * hidden :])
        add(o + "attn_out", tensor(a + "attn.Wo.weight"))
        add(o + "ffn_norm", tensor(a + "mlp_norm.weight"))
        wi = tensor(a + "mlp.Wi.weight")
        add(o + "ffn_act", wi[:inner])
        add(o + "ffn_gate", wi[inner:])
        add(o + "ffn_down", tensor(a + "mlp.Wo.weight"))
    add("text.final_norm", tensor(b + "final_norm.weight"))

def projector(source, out):
    """A PretrainedConditionProjector of the backbone's output: a linear map plus an RMS-normed residual MLP."""
    add(out + ".weight", tensor(source + "projector.weight"))
    add(out + ".bias", tensor(source + "projector.bias"))
    add(out + ".res_norm", tensor(source + "residual_norm.weight"))
    add(out + ".res_up.weight", tensor(source + "residual_up.weight"))
    add(out + ".res_up.bias", tensor(source + "residual_up.bias"))
    add(out + ".res_down.weight", tensor(source + "residual_down.weight"))
    add(out + ".res_down.bias", tensor(source + "residual_down.bias"))


projector("text_encoder.", "text.proj")
add("text.norm", tensor("text_norm.weight"))
if caption:
    projector("caption_encoder.", "caption.proj")
    add("caption.norm", tensor("caption_norm.weight"))


def swiglu(prefix_in, prefix_out):
    add(prefix_out + "ffn_gate", tensor(prefix_in + "w1.weight"))
    add(prefix_out + "ffn_up", tensor(prefix_in + "w3.weight"))
    add(prefix_out + "ffn_down", tensor(prefix_in + "w2.weight"))


# The speaker encoder: a pre-norm transformer on the reference latent in patches of four frames.
add("speaker.in_proj.weight", tensor("speaker_encoder.in_proj.weight"))
add("speaker.in_proj.bias", tensor("speaker_encoder.in_proj.bias"))
for i in range(int(config["speaker_layers"])):
    a, o = f"speaker_encoder.blocks.{i}.", f"speaker.blk.{i}."
    add(o + "attn_norm", tensor(a + "attention_norm.weight"))
    for x in ("q", "k", "v", "o"):
        add(o + f"attn_{x}", tensor(a + f"attention.w{x}.weight"))
    add(o + "attn_gate", tensor(a + "attention.gate.weight"))
    add(o + "q_norm", tensor(a + "attention.q_norm.weight"))
    add(o + "k_norm", tensor(a + "attention.k_norm.weight"))
    add(o + "ffn_norm", tensor(a + "mlp_norm.weight"))
    swiglu(a + "mlp.", o)
add("speaker.norm", tensor("speaker_norm.weight"))

# The duration predictor; without a caption its caption vector is the learned null one, and without a reference its
# speaker vector.
d = "duration_predictor."
add("duration.in_proj.weight", tensor(d + "token_input_proj.weight"))
add("duration.in_proj.bias", tensor(d + "token_input_proj.bias"))
for i in range(int(config["duration_layers"])):
    a, o = f"{d}token_blocks.{i}.", f"duration.blk.{i}."
    add(o + "norm", tensor(a + "norm.weight"))
    add(o + "mod.weight", tensor(a + "modulation.weight"))
    add(o + "mod.bias", tensor(a + "modulation.bias"))
    add(o + "caption_mod.weight", tensor(a + "caption_modulation.weight"))
    add(o + "caption_mod.bias", tensor(a + "caption_modulation.bias"))
    swiglu(a + "mlp.", o)
add("duration.out_norm", tensor(d + "token_out_norm.weight"))
add("duration.out_proj.weight", tensor(d + "token_out_proj.weight"))
add("duration.out_proj.bias", tensor(d + "token_out_proj.bias"))
add("duration.null_caption", tensor(d + "null_caption"))
if null_speaker:
    add("duration.null_speaker", tensor(d + "null_speaker"))

# The DiT.
for i, layer in enumerate((0, 2, 4)):
    add(f"dit.cond.{i}", tensor(f"cond_module.{layer}.weight"))
    if meanflow:
        add(f"dit.delta_cond.{i}", tensor(f"delta_cond_module.{layer}.weight"))
add("dit.in_proj.weight", tensor("in_proj.weight"))
add("dit.in_proj.bias", tensor("in_proj.bias"))
for i in range(int(config["num_layers"])):
    a, o = f"blocks.{i}.", f"dit.blk.{i}."
    for x in ("q", "k", "v", "o"):
        add(o + f"attn_{x}", tensor(a + f"attention.w{x}.weight"))
    add(o + "attn_gate", tensor(a + "attention.gate.weight"))
    for x in ("k", "v"):
        add(o + f"attn_{x}_text", tensor(a + f"attention.w{x}_text.weight"))
        add(o + f"attn_{x}_speaker", tensor(a + f"attention.w{x}_speaker.weight"))
        if caption:
            add(o + f"attn_{x}_caption", tensor(a + f"attention.w{x}_caption.weight"))
    add(o + "q_norm", tensor(a + "attention.q_norm.weight"))
    add(o + "k_norm", tensor(a + "attention.k_norm.weight"))
    swiglu(a + "mlp.", o)
    for ada, out in (("attention_adaln", "attn_ada"), ("mlp_adaln", "ffn_ada")):
        for part in ("shift", "scale", "gate"):
            add(o + f"{out}.{part}.down", tensor(a + f"{ada}.{part}_down.weight"))
            add(o + f"{out}.{part}.up.weight", tensor(a + f"{ada}.{part}_up.weight"))
            add(o + f"{out}.{part}.up.bias", tensor(a + f"{ada}.{part}_up.bias"))
add("dit.out_norm", tensor("out_norm.weight"))
add("dit.out_proj.weight", tensor("out_proj.weight"))
add("dit.out_proj.bias", tensor("out_proj.bias"))


# ---------------------------------------------------------------- the codec, in float32
def array(t):
    return t.detach().float().numpy()


def add_codec(out_name, data):
    w.add_tensor("codec." + out_name, np.ascontiguousarray(data, dtype=np.float32))


def conv(prefix, module):
    """A stride-1 Conv1d: weight [out, in, k] stored as [k, out, in]."""
    assert module.stride[0] == 1 and module.padding[0] == (module.kernel_size[0] - 1) * module.dilation[0] // 2
    add_codec(prefix + ".weight", np.transpose(array(module.weight), (2, 0, 1)))
    add_codec(prefix + ".bias", array(module.bias))


def snake(prefix, module):
    """Snake: x + sin(alpha x)^2 / (alpha + 1e-9), with the reciprocal computed in float32 as dacvae does."""
    alpha = array(module.alpha).reshape(-1)
    add_codec(prefix + ".alpha", alpha)
    add_codec(prefix + ".inv_alpha", np.float32(1.0) / (alpha + np.float32(1e-9)))


def residual(prefix, unit):
    snake(prefix + ".snake1", unit.block[0])
    conv(prefix + ".conv1", unit.block[1])
    snake(prefix + ".snake2", unit.block[2])
    conv(prefix + ".conv2", unit.block[3])


# The encoder and the mean of the bottleneck, which turn a reference voice into the latent the speaker encoder reads.
encoder = codec.encoder.block
conv("enc.conv_in", encoder[0])
for i, stride in enumerate(encoder_rates):
    block = encoder[i + 1].block
    e = f"enc.blk.{i}"
    # The three residual units of dilations 1, 3 and 9, which the C++ runs as the architecture's.
    for j in range(3):
        assert block[j].block[1].dilation[0] == 3**j
        residual(f"{e}.res.{j}", block[j])
    snake(e + ".snake", block[3])
    down = block[4]
    assert down.stride[0] == stride and down.kernel_size[0] == 2 * stride and down.padding[0] == stride // 2
    weight = array(down.weight)
    add_codec(e + ".down.first", np.transpose(weight[:, :, :stride], (0, 2, 1)).reshape(weight.shape[0], -1))
    add_codec(e + ".down.second", np.transpose(weight[:, :, stride:], (0, 2, 1)).reshape(weight.shape[0], -1))
    add_codec(e + ".down.bias", array(down.bias))
snake("enc.snake", encoder[len(encoder_rates) + 1])
conv("enc.conv_out", encoder[len(encoder_rates) + 2])

# The bottleneck's mean: the first half of in_proj's channels; Irodori-TTS encodes deterministically.
latent_dim = int(codec.quantizer.codebook_dim)
in_proj = codec.quantizer.in_proj
add_codec("bottleneck.mean.weight", array(in_proj.weight)[:latent_dim, :, 0])
add_codec("bottleneck.mean.bias", array(in_proj.bias)[:latent_dim])

# The decoder. Of each block's layers the forward pass uses the Snake, the transposed convolution and the
# residual units of dilation 1, 3 and 9 (the other layers belong to the watermark's path). Irodori-TTS
# replaces the watermark with the first Snake, convolution and tanh of its encoder block.
conv("dec.in_proj", codec.quantizer.out_proj)
conv("dec.conv_in", codec.decoder.model[0])
for i, stride in enumerate(decoder_rates):
    block = codec.decoder.model[i + 1].block
    e = f"dec.blk.{i}"
    snake(e + ".snake", block[0])
    up = block[1]
    assert up.stride[0] == stride and up.kernel_size[0] == 2 * stride and up.padding[0] == stride // 2
    assert stride % 2 == 0 and up.output_padding[0] == 0
    add_codec(e + ".up.weight", np.transpose(array(up.weight), (2, 1, 0)))
    add_codec(e + ".up.bias", array(up.bias))
    for j, layer in enumerate((4, 5, 8)):
        assert block[layer].block[1].dilation[0] == 3**j
        residual(f"{e}.res.{j}", block[layer])
watermark = codec.decoder.wm_model.encoder_block.pre
snake("dec.out_snake", watermark[0])
conv("dec.conv_out", watermark[1])

assert converted == set(checkpoint.keys()), sorted(set(checkpoint.keys()) - converted)

if has_sref:
    def sref_tensor(key):
        return sref_state[key].detach().cpu().float().numpy()

    add("sref.dec.mean_anchor", sref_tensor("mean_anchor"))
    for layer_name in ("fc1", "ln1", "fc2", "ln2", "fc_out"):
        add(f"sref.dec.{layer_name}.weight", sref_tensor(f"{layer_name}.weight"))
        add(f"sref.dec.{layer_name}.bias", sref_tensor(f"{layer_name}.bias"))
    if sref_rms_cal:
        rms_scale = torch.nn.functional.softplus(sref_state["rms_scale_logits"].detach().cpu().float()).reshape(-1).numpy()
        add("sref.dec.rms_scale", rms_scale)
    add("sref.prior.gmm.weights", gmm_weights)
    add("sref.prior.gmm.means", gmm_means)
    add("sref.prior.gmm.stds", gmm_stds)

# The model's identity and languages in the GGUF specification's general keys, which name the file. They follow the
# tensors, whose parameters give the size label, and then go first after general.architecture, since GGUFWriter
# writes the keys in the order they were added.
parts = dict(NAMES[args.model])
if has_sref:
    parts["finetune"] = f"{parts['finetune']}-sref" if parts["finetune"] else "sref"
label = size_label(*w.get_total_parameter_count())
repository = f"https://huggingface.co/{pin['repository']}"
w.add_name(pin["repository"].split("/")[1])
w.add_organization(pin["repository"].split("/")[0])
w.add_basename(parts["basename"])
w.add_size_label(label)
if parts["finetune"]:
    w.add_finetune(parts["finetune"])
w.add_version(parts["version"])
w.add_license(LICENSES[card["license"]])
w.add_source_url(f"{repository}/tree/{pin['revision']}")
w.add_source_repo_url(repository)
w.add_file_type(LlamaFileType.ALL_F32)
w.add_languages(sorted(card["language"]))
w.kv_data[0] = dict(sorted(w.kv_data[0].items(), key=lambda item: not item[0].startswith("general.")))

path = os.path.join(args.out_dir, naming_convention(None, parts["basename"], parts["finetune"], parts["version"], label, "f32") + ".gguf")
w.write_header_to_file(path)
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", path, "with the codec", sha256)
