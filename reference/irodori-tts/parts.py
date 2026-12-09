"""The parts of the GGUF file that every converter of Irodori-TTS writes alike, reference/irodori-tts/convert.py for v4
and reference/irodori-tts-v5/convert.py for v5: the codec, the tokenizer, ModernBERT-ja, the condition projectors, the
latent encoders (the speaker's and the preceding audio's), and the model's identity in the GGUF specification's general
keys, which name the file.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a Linear weight [out, in] is stored as is
(ne = [in, out]). Every tensor is written in float32; `speech quantize` makes the other weight types of the file.

The codec's weight normalization is folded by the dacvae library itself (remove_weight_norm). Every convolution
weight is stored as numpy [k, out, in] (ne = [in, out, k]), so that tap k is a plain [in, out] matrix: the C++ side
runs a convolution as one matrix product per tap on channel-first activations. A transposed convolution's weight
[in, out, k] is stored the same way as [k, out, in]. A strided convolution of width 2s is stored as its two halves,
each [out, s * in] with the input channel fastest, so that it runs as two matrix products on the input cut into
frames of s samples.
"""

import hashlib
import json
import os
import struct

import numpy as np
import torch
from dacvae import DACVAE
from gguf import GGUFValueType, GGUFWriter, LlamaFileType, naming_convention, size_label

ARCH = "irodori-tts"
P = f"{ARCH}."
# Each layout the converters of Irodori-TTS have written, with the first release of speech.cpp whose reader takes it;
# BASE_LAYOUT is written without sref (compatible with upstream 0.15.0) and SREF_LAYOUT when sref weights are embedded.
RELEASES = {1: "0.7.0", 2: "0.8.0", 3: "0.8.7", 4: "0.15.0", 5: "0.15.1"}
BASE_LAYOUT = 4
SREF_LAYOUT = 5
LAYOUT = BASE_LAYOUT
# The SPDX identifier of each license a model card names.
LICENSES = {"mit": "MIT", "gemma": "gemma"}


class Writer:
    """A GGUFWriter of the architecture, with the checkpoint whose tensors it converts, every one of them by the end."""

    def __init__(self, checkpoint):
        self.w = GGUFWriter(None, ARCH)
        self.checkpoint = checkpoint
        self.converted = set()

    def array(self, key, values, element):
        """An array with its element type given, not inferred from its first value."""
        self.w.add_key_value(key, list(values), GGUFValueType.ARRAY, sub_type=element)

    def tensor(self, key):
        """The checkpoint's tensor `key` in float32, counted as converted."""
        self.converted.add(key)
        return self.checkpoint.get_tensor(key).astype(np.float32)

    def add(self, out_name, data):
        self.w.add_tensor(out_name, np.ascontiguousarray(data, dtype=np.float32))

    def check_converted(self):
        assert self.converted == set(self.checkpoint.keys()), sorted(set(self.checkpoint.keys()) - self.converted)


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


def load_codec(weights, latent_dim):
    """The official codec of `weights` with its weight normalization folded, and the SHA-256 of it before the folding."""
    codec = DACVAE.load(weights).eval()
    assert int(codec.hop_length) == int(np.prod([int(r) for r in codec.encoder_rates]))
    assert int(codec.quantizer.codebook_dim) == int(latent_dim), "the model's latent is not the codec's"
    sha256 = codec_sha256(codec)
    for module in codec.modules():
        try:
            torch.nn.utils.remove_weight_norm(module)
        except ValueError:
            pass
    return codec, sha256


def write_codec(out, codec, sha256):
    """The codec's keys and tensors: the encoder and the mean of the bottleneck, which turn a reference voice into the
    latent the speaker encoder reads, and the decoder."""
    w = out.w
    encoder_rates = [int(r) for r in codec.encoder_rates]
    decoder_rates = [int(r) for r in codec.decoder_rates]
    w.add_uint32(P + "codec.hop_length", int(codec.hop_length))
    out.array(P + "codec.encoder_rates", encoder_rates, GGUFValueType.INT32)
    out.array(P + "codec.decoder_rates", decoder_rates, GGUFValueType.INT32)
    w.add_string(P + "codec.sha256", sha256)

    def array(t):
        return t.detach().float().numpy()

    def add(out_name, data):
        out.add("codec." + out_name, data)

    def conv(prefix, module):
        """A stride-1 Conv1d: weight [out, in, k] stored as [k, out, in]."""
        assert module.stride[0] == 1 and module.padding[0] == (module.kernel_size[0] - 1) * module.dilation[0] // 2
        add(prefix + ".weight", np.transpose(array(module.weight), (2, 0, 1)))
        add(prefix + ".bias", array(module.bias))

    def snake(prefix, module):
        """Snake: x + sin(alpha x)^2 / (alpha + 1e-9), with the reciprocal computed in float32 as dacvae does."""
        alpha = array(module.alpha).reshape(-1)
        add(prefix + ".alpha", alpha)
        add(prefix + ".inv_alpha", np.float32(1.0) / (alpha + np.float32(1e-9)))

    def residual(prefix, unit):
        snake(prefix + ".snake1", unit.block[0])
        conv(prefix + ".conv1", unit.block[1])
        snake(prefix + ".snake2", unit.block[2])
        conv(prefix + ".conv2", unit.block[3])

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
        add(e + ".down.first", np.transpose(weight[:, :, :stride], (0, 2, 1)).reshape(weight.shape[0], -1))
        add(e + ".down.second", np.transpose(weight[:, :, stride:], (0, 2, 1)).reshape(weight.shape[0], -1))
        add(e + ".down.bias", array(down.bias))
    snake("enc.snake", encoder[len(encoder_rates) + 1])
    conv("enc.conv_out", encoder[len(encoder_rates) + 2])

    # The bottleneck's mean: the first half of in_proj's channels; Irodori-TTS encodes deterministically.
    latent_dim = int(codec.quantizer.codebook_dim)
    in_proj = codec.quantizer.in_proj
    add("bottleneck.mean.weight", array(in_proj.weight)[:latent_dim, :, 0])
    add("bottleneck.mean.bias", array(in_proj.bias)[:latent_dim])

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
        add(e + ".up.weight", np.transpose(array(up.weight), (2, 1, 0)))
        add(e + ".up.bias", array(up.bias))
        for j, layer in enumerate((4, 5, 8)):
            assert block[layer].block[1].dilation[0] == 3**j
            residual(f"{e}.res.{j}", block[layer])
    watermark = codec.decoder.wm_model.encoder_block.pre
    snake("dec.out_snake", watermark[0])
    conv("dec.conv_out", watermark[1])


def write_tokenizer(out, folder):
    """The SentencePiece tokenizer of tokenizer.json in `folder`: ModernBERT-ja's Unigram model, with its scores in
    float64 as tokenizer.json has them, since the Viterbi path compares their sums, or Gemma's BPE model, with its merges
    in the order of their rank, each as the ids of its two pieces. The added tokens past the model's pieces (v5's
    control tokens) follow them; the Unigram model scores only its own pieces, since the added tokens are split out of
    the text before it runs."""
    w = out.w
    tokenizer = json.load(open(os.path.join(folder, "tokenizer.json"), encoding="utf-8"))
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
    pieces = len(tokens)
    for added in sorted(tokenizer["added_tokens"], key=lambda a: a["id"]):
        if added["id"] >= pieces:
            assert added["id"] == len(tokens) and added["content"] not in tokens
            tokens.append(added["content"])
        assert tokens[added["id"]] == added["content"] and not added["normalized"]
        assert not (added["lstrip"] or added["rstrip"] or added["single_word"])
    tokenizer_config = json.load(open(os.path.join(folder, "tokenizer_config.json"), encoding="utf-8"))
    w.add_string(P + "tokenizer.model", "bpe" if model["type"] == "BPE" else "unigram")
    out.array(P + "tokenizer.tokens", tokens, GGUFValueType.STRING)
    if model["type"] == "BPE":
        assert pieces == len(tokens)
        out.array(P + "tokenizer.merges_left", [vocab[a] for a, _ in merges], GGUFValueType.INT32)
        out.array(P + "tokenizer.merges_right", [vocab[b] for _, b in merges], GGUFValueType.INT32)
    else:
        out.array(P + "tokenizer.scores", [float(score) for _, score in model["vocab"]], GGUFValueType.FLOAT64)
    out.array(P + "tokenizer.added_ids", [int(added["id"]) for added in tokenizer["added_tokens"]], GGUFValueType.INT32)
    w.add_uint32(P + "tokenizer.bos_id", tokens.index(tokenizer_config["bos_token"]))
    w.add_uint32(P + "tokenizer.unknown_id", tokens.index(model["unk_token"]) if model["type"] == "BPE" else int(model["unk_id"]))
    return tokens


def write_modernbert_keys(out, text_config):
    """The keys of ModernBERT-ja, the text backbone, which a caption's own backbone shares."""
    w = out.w
    assert text_config["hidden_activation"] == "gelu" and not text_config["norm_bias"]
    assert not text_config["attention_bias"] and not text_config["mlp_bias"]
    w.add_float32(P + "text.norm_eps", float(text_config["norm_eps"]))
    # A local layer attends to the tokens at most local_attention / 2 away on either side.
    w.add_uint32(P + "text.window", int(text_config["local_attention"]) // 2)


def write_modernbert(out, source, prefix, text_config):
    """ModernBERT-ja's tensors under `source` in the checkpoint as "<prefix>*": the fused query, key and value projection
    is split, and so is the MLP's input projection into the half that goes through GELU and the half that gates it."""
    hidden = int(text_config["hidden_size"])
    inner = int(text_config["intermediate_size"])
    out.add(prefix + "embd", out.tensor(source + "embeddings.tok_embeddings.weight"))
    out.add(prefix + "embd_norm", out.tensor(source + "embeddings.norm.weight"))
    for i in range(int(text_config["num_hidden_layers"])):
        a, o = f"{source}layers.{i}.", f"{prefix}blk.{i}."
        if i > 0:
            out.add(o + "attn_norm", out.tensor(a + "attn_norm.weight"))
        qkv = out.tensor(a + "attn.Wqkv.weight")
        out.add(o + "attn_q", qkv[:hidden])
        out.add(o + "attn_k", qkv[hidden : 2 * hidden])
        out.add(o + "attn_v", qkv[2 * hidden :])
        out.add(o + "attn_out", out.tensor(a + "attn.Wo.weight"))
        out.add(o + "ffn_norm", out.tensor(a + "mlp_norm.weight"))
        wi = out.tensor(a + "mlp.Wi.weight")
        out.add(o + "ffn_act", wi[:inner])
        out.add(o + "ffn_gate", wi[inner:])
        out.add(o + "ffn_down", out.tensor(a + "mlp.Wo.weight"))
    out.add(prefix + "final_norm", out.tensor(source + "final_norm.weight"))


def write_projector(out, source, prefix):
    """A PretrainedConditionProjector of the backbone's output: a linear map plus an RMS-normed residual MLP."""
    out.add(prefix + ".weight", out.tensor(source + "projector.weight"))
    out.add(prefix + ".bias", out.tensor(source + "projector.bias"))
    out.add(prefix + ".res_norm", out.tensor(source + "residual_norm.weight"))
    out.add(prefix + ".res_up.weight", out.tensor(source + "residual_up.weight"))
    out.add(prefix + ".res_up.bias", out.tensor(source + "residual_up.bias"))
    out.add(prefix + ".res_down.weight", out.tensor(source + "residual_down.weight"))
    out.add(prefix + ".res_down.bias", out.tensor(source + "residual_down.bias"))


def write_swiglu(out, source, prefix):
    out.add(prefix + "ffn_gate", out.tensor(source + "w1.weight"))
    out.add(prefix + "ffn_up", out.tensor(source + "w3.weight"))
    out.add(prefix + "ffn_down", out.tensor(source + "w2.weight"))


def write_latent_encoder(out, source, prefix, layers):
    """A pre-norm transformer on a latent in patches (the official LatentEncoder, or v4's speaker encoder)."""
    out.add(prefix + "in_proj.weight", out.tensor(source + "in_proj.weight"))
    out.add(prefix + "in_proj.bias", out.tensor(source + "in_proj.bias"))
    for i in range(layers):
        a, o = f"{source}blocks.{i}.", f"{prefix}blk.{i}."
        out.add(o + "attn_norm", out.tensor(a + "attention_norm.weight"))
        for x in ("q", "k", "v", "o"):
            out.add(o + f"attn_{x}", out.tensor(a + f"attention.w{x}.weight"))
        out.add(o + "attn_gate", out.tensor(a + "attention.gate.weight"))
        out.add(o + "q_norm", out.tensor(a + "attention.q_norm.weight"))
        out.add(o + "k_norm", out.tensor(a + "attention.k_norm.weight"))
        out.add(o + "ffn_norm", out.tensor(a + "mlp_norm.weight"))
        write_swiglu(out, a + "mlp.", o)


def add_sref_args(parser):
    """Add optional CLI arguments for local model/codec dirs and embedding an sref decoder + GMM prior."""
    parser.add_argument("--model-dir", default=None, help="Local model directory containing model.safetensors (skips HF download)")
    parser.add_argument("--codec-dir", default=None, help="Local DACVAE directory containing weights.pth (skips HF download)")
    parser.add_argument("--sref-decoder", default=None, help="Path to sref decoder_only.pt or decoder_and_codes.pt")
    parser.add_argument("--sref-gmm", default=None, help="Path to sref P2_gmm.npz")


def load_sref(decoder_path, gmm_path, speaker_dim):
    """Load and validate an sref bottleneck decoder checkpoint and GMM prior archive, or return None."""
    if not decoder_path and not gmm_path:
        return None
    if not (decoder_path and gmm_path):
        raise ValueError("Both --sref-decoder and --sref-gmm must be provided together.")

    ckpt = torch.load(decoder_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["state_dict"]
    speaker_dim = int(speaker_dim)
    latent_dim = int(cfg["latent_dim"])
    num_tokens = int(cfg["num_tokens"])
    h1 = int(cfg["hidden_dim_1"])
    h2 = int(cfg["hidden_dim_2"])
    assert latent_dim > 0 and num_tokens > 0 and h1 > 0 and h2 > 0
    rms_cal = bool(cfg.get("use_rms_calibration", True))
    assert int(cfg["speaker_dim"]) == speaker_dim, (
        f"sref speaker_dim {cfg['speaker_dim']} != model speaker_dim {speaker_dim}"
    )

    expected_dec_shapes = {
        "mean_anchor": (num_tokens, speaker_dim),
        "fc1.weight": (h1, latent_dim),
        "fc1.bias": (h1,),
        "ln1.weight": (h1,),
        "ln1.bias": (h1,),
        "fc2.weight": (h2, h1),
        "fc2.bias": (h2,),
        "ln2.weight": (h2,),
        "ln2.bias": (h2,),
        "fc_out.weight": (num_tokens * speaker_dim, h2),
        "fc_out.bias": (num_tokens * speaker_dim,),
    }
    for key, shape in expected_dec_shapes.items():
        assert tuple(state[key].shape) == shape, f"sref {key} shape {tuple(state[key].shape)} != {shape}"
    if rms_cal:
        assert int(state["rms_scale_logits"].numel()) == num_tokens

    with np.load(gmm_path, allow_pickle=False) as npz:
        num_bands = int(npz["num_bands"])
        assert num_bands > 0, f"sref num_bands must be positive, got {num_bands}"
        band_weights = [np.asarray(npz[f"weights_{b}"], dtype=np.float32) for b in range(num_bands)]
        band_means = [np.asarray(npz[f"means_{b}"], dtype=np.float32) for b in range(num_bands)]
        band_stds = [np.asarray(npz[f"stds_{b}"], dtype=np.float32) for b in range(num_bands)]

    for b in range(num_bands):
        assert band_weights[b].ndim == 1 and band_weights[b].shape[0] > 0, (
            f"invalid weights_{b} shape {band_weights[b].shape}"
        )
    num_components = max(int(bw.shape[0]) for bw in band_weights)
    gmm_weights = np.zeros((num_bands, num_components), dtype=np.float32)
    gmm_means = np.zeros((num_bands, num_components, latent_dim), dtype=np.float32)
    gmm_stds = np.zeros((num_bands, num_components, latent_dim), dtype=np.float32)
    for b in range(num_bands):
        nc = int(band_weights[b].shape[0])
        assert band_means[b].shape == (nc, latent_dim) and band_stds[b].shape == (nc, latent_dim)
        assert np.all(np.isfinite(band_weights[b])) and np.all(np.isfinite(band_means[b])) and np.all(np.isfinite(band_stds[b]))
        assert np.all(band_stds[b] >= 0.0), f"stds_{b} contains negative values"
        bw = band_weights[b].astype(np.float64)
        bw_sum = float(bw.sum())
        assert bw_sum > 0.0 and np.all(bw >= 0.0)
        gmm_weights[b, :nc] = (bw / bw_sum).astype(np.float32)
        gmm_means[b, :nc] = band_means[b]
        gmm_stds[b, :nc] = band_stds[b]

    return {
        "state": state,
        "latent_dim": latent_dim,
        "num_tokens": num_tokens,
        "hidden_dim_1": h1,
        "hidden_dim_2": h2,
        "rms_calibration": rms_cal,
        "num_bands": num_bands,
        "num_components": num_components,
        "gmm_weights": gmm_weights,
        "gmm_means": gmm_means,
        "gmm_stds": gmm_stds,
    }


def write_sref_keys(out, sref):
    """Write irodori-tts.sref.* metadata keys when embedding sref weights."""
    if sref is None:
        return
    w = out.w
    w.add_bool(P + "sref", True)
    w.add_uint32(P + "sref.latent_dim", sref["latent_dim"])
    w.add_uint32(P + "sref.num_tokens", sref["num_tokens"])
    w.add_uint32(P + "sref.hidden_dim_1", sref["hidden_dim_1"])
    w.add_uint32(P + "sref.hidden_dim_2", sref["hidden_dim_2"])
    w.add_bool(P + "sref.rms_calibration", sref["rms_calibration"])
    w.add_string(P + "sref.prior", "gmm")
    w.add_uint32(P + "sref.gmm.num_bands", sref["num_bands"])
    w.add_uint32(P + "sref.gmm.num_components", sref["num_components"])


def write_sref_tensors(out, sref):
    """Write sref.dec.* and sref.prior.gmm.* tensors when embedding sref weights."""
    if sref is None:
        return
    state = sref["state"]

    def sref_tensor(key):
        return state[key].detach().cpu().float().numpy()

    out.add("sref.dec.mean_anchor", sref_tensor("mean_anchor"))
    for layer_name in ("fc1", "ln1", "fc2", "ln2", "fc_out"):
        out.add(f"sref.dec.{layer_name}.weight", sref_tensor(f"{layer_name}.weight"))
        out.add(f"sref.dec.{layer_name}.bias", sref_tensor(f"{layer_name}.bias"))
    if sref["rms_calibration"]:
        rms_scale = torch.nn.functional.softplus(state["rms_scale_logits"].detach().cpu().float()).reshape(-1).numpy()
        out.add("sref.dec.rms_scale", rms_scale)
    out.add("sref.prior.gmm.weights", sref["gmm_weights"])
    out.add("sref.prior.gmm.means", sref["gmm_means"])
    out.add("sref.prior.gmm.stds", sref["gmm_stds"])


def sref_name_parts(name_parts, sref):
    """Return GGUF naming parts with '-sref' appended to finetune when sref weights are embedded."""
    out_parts = dict(name_parts)
    if sref is not None:
        out_parts["finetune"] = f"{out_parts['finetune']}-sref" if out_parts["finetune"] else "sref"
    return out_parts


def write_identity_and_save(out, pin, card, parts, out_dir):
    """The model's identity and languages in the GGUF specification's general keys, which name the file, then the file.
    They follow the tensors, whose parameters give the size label, and then go first after general.architecture, since
    GGUFWriter writes the keys in the order they were added. Returns the file's path."""
    w = out.w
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

    path = os.path.join(out_dir, naming_convention(None, parts["basename"], parts["finetune"], parts["version"], label, "f32") + ".gguf")
    w.write_header_to_file(path)
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
