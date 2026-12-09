"""Converts a pinned Cohere Transcribe 2.0 checkpoint to the one GGUF file the C++ port reads.

usage: uv run python convert.py <cohere-transcribe-2.0|cohere-transcribe-2.0-nano> <out dir>

Writes cohere-transcribe-<size>-v2.0-F32.gguf, named under GGUF's naming convention, in layout 2: the feature
extractor's window and mel filterbank, the encoder's subsampling and conformer layers, the bridge to the decoder, the
decoder with its tokenizer, the prompt's tokens and the decoding's limits, the alignment heads with their tokenizer,
each tokenizer's merges and character map, and the marks that end a segment of a timed transcript, with every
constant the C++ reads and the model's identity in the GGUF specification's general keys. The constants come from the
checkpoint's config.json, processor_config.json, generation_config.json and tokenizer files, and where it has none
from transformers' cohere_asr_v2 (the feature extractor's guards, the languages written without spaces and the script
test of an undetected language), pinned by uv.lock.

The weights are read from transformers' model, which maps the checkpoint's names to its own, rather than from the
checkpoint. The window and the filterbank are the feature extractor's, which transformers computes in float32 and uses
in place of the checkpoint's bfloat16 copies. Every tensor is written in float32; `speech quantize` makes the other
weight types of the file, each tensor in the type src/families/cohere-transcribe/layout.cpp gives it. Each convolution
module's batch norm is folded into its depthwise convolution, which it follows in evaluation.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a Linear weight [out, in] is stored as is
(ne = [in, out]), and a Conv2d weight [out, in, height, width] as is (ne = [width, height, in, out]), with the mel axis
as the width and time as the height.
"""

import argparse
import base64
import json
import os
import re

import numpy as np
import torch
from gguf import GGUFValueType, GGUFWriter, LlamaFileType, naming_convention, size_label
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr import feature_extraction_cohere_asr
from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2

from pins import MODELS, snapshot

ARCH = "cohere-transcribe"
# Each layout this converter has written, with the first release of speech.cpp whose reader takes it; it writes the
# last.
RELEASES = {1: "0.13.0", 2: "0.14.0"}
LAYOUT = max(RELEASES)
BASENAME = "cohere-transcribe"
VERSION = "v2.0"
LICENSE = "Apache-2.0"
# speech.cpp's segments of a timed transcript, as reference/fastconformer's files cut them: NeMo's default segment
# separators, which end a segment at the end of a word, and the marks that end one wherever they stand in the languages
# the model writes without spaces.
SEGMENT_SEPARATORS = [".", "?", "!"]
SEGMENT_BREAKS = ["\u3002", "\uff1f", "\uff01"]
# The alignment tokenizer's normalizer but for its character map, which tokenizer.cpp's normalize_alignment() runs.
ALIGNMENT_NORMALIZERS = [
    {"type": "Replace", "pattern": {"Regex": "[\\s\\x{1C}-\\x{1F}]+"}, "content": " "},
    {"type": "Replace", "pattern": {"Regex": "(?<=[\\p{Nd}\\p{No}])\\x{066B}(?=[\\p{Nd}\\p{No}])"}, "content": "."},
    {"type": "Replace", "pattern": {"Regex": "[[\\p{C}\\p{P}\\p{S}]&&[^.]]|\\.(?![\\p{Nd}\\p{No}])|(?<![\\p{Nd}\\p{No}])\\."}, "content": ""},
    {"type": "Strip", "strip_left": True, "strip_right": True},
    {"type": "Precompiled"},
    {"type": "Prepend", "prepend": "\u2581"},
    {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
]

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(MODELS))
parser.add_argument("out_dir")
args = parser.parse_args()
pin = MODELS[args.model]
folder = snapshot(pin)


def read_json(name):
    with open(os.path.join(folder, name)) as f:
        return json.load(f)


config = read_json("config.json")
generation = read_json("generation_config.json")
processor = AutoProcessor.from_pretrained(folder)
extractor = processor.feature_extractor
tokenizer = processor.tokenizer
model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, dtype=torch.float32).eval()
sd = {k: v.detach().double().numpy() for k, v in model.state_dict().items()}
enc, dec, head = model.config.encoder_config, model.config.decoder_config, model.config.alignment_head_config

# What the port computes and the converter does not write a key for, because the official code fixes it.
assert enc.hidden_act == "silu" and enc.subsampling_act == "silu" and dec.hidden_act == "silu"
assert enc.rope_parameters["rope_type"] == "default" and dec.rope_parameters["rope_type"] == "default"
assert enc.qk_norm and not enc.attention_bias and enc.attention_output_bias and enc.mlp_bias and enc.convolution_bias
assert not dec.attention_bias and not dec.mlp_bias and getattr(dec, "sliding_window", None) is None
assert enc.subsampling_conv_kernel_size == 3 and enc.subsampling_conv_stride == 2
assert enc.feed_forward_residual_scale == 0.5 and model.config.tie_word_embeddings
assert enc.hidden_size % enc.num_attention_heads == 0 and enc.num_mel_bins == extractor.feature_size
assert head.hidden_act == "gelu" and processor.word_start_token == "\u2581"
assert dec.num_attention_heads * dec.head_dim == dec.hidden_size
assert generation.get("num_beams", 1) == 1 and not generation.get("do_sample", False)
assert extractor.sampling_rate == 16000 and extractor.padding_value == 0.0
assert extractor.win_length <= extractor.n_fft

# The languages: general.languages holds the chat template's, which are already ISO 639-1 codes, sorted.
languages = sorted(processing_cohere_asr_v2.LANGUAGES)
assert languages == read_json("processor_config.json")["prompt_slots"]["language"]["values"]


def prompt_ids(language, mode):
    """The decoder prompt the processor builds for a request, which every chunk of its audio starts with."""
    inputs = processor.apply_transcription_request(np.zeros(16000, dtype=np.float32), language=language, transcript_mode=mode)
    return inputs["decoder_input_ids"][0].tolist()


# The prompt is a prefix, the mode's token and the language's: each request's prompt is checked to be made of them.
modes = ["verbatim", "clean"]
prefix = tokenizer.convert_tokens_to_ids(["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"])
mode_ids = tokenizer.convert_tokens_to_ids([f"<|{mode}|>" for mode in modes])
language_ids = tokenizer.convert_tokens_to_ids([f"<|{language}|>" for language in languages])
auto_id = tokenizer.convert_tokens_to_ids("<|unklang|>")
for m, mode in enumerate(modes):
    for language, language_id in list(zip(languages, language_ids)) + [(None, auto_id)]:
        assert prompt_ids(language, mode) == prefix + [mode_ids[m], language_id], (language, mode)

# The tokenizer: its pieces by id, and the special tokens that decode(skip_special_tokens=True) leaves out.
vocab = tokenizer.get_vocab()
assert sorted(vocab.values()) == list(range(dec.vocab_size))
tokens = [None] * dec.vocab_size
for piece, i in vocab.items():
    tokens[i] = piece
special_ids = sorted(tokenizer.all_special_ids)
tokenizer_json = read_json("tokenizer.json")
assert tokenizer_json["model"]["type"] == "BPE" and tokenizer_json["model"]["byte_fallback"]
assert [d["type"] for d in tokenizer_json["decoder"]["decoders"]] == ["Replace", "ByteFallback", "Fuse", "Strip"]
assert tokenizer_json["decoder"]["decoders"][3] == {"type": "Strip", "content": " ", "start": 1, "stop": 0}
# words.cpp's tokenize(): the text split at the added tokens, all of them special, and each run between them normalized
# by the character map, a "\u2581" before it and one for each space, then BPE with byte fallback.
assert all(a["special"] for a in tokenizer_json["added_tokens"]) and sorted(a["id"] for a in tokenizer_json["added_tokens"]) == special_ids
assert tokenizer_json["pre_tokenizer"] is None
normalizers = tokenizer_json["normalizer"]["normalizers"]
assert tokenizer_json["normalizer"]["type"] == "Sequence" and [n["type"] for n in normalizers] == ["Precompiled", "Prepend", "Replace"]
assert normalizers[1:] == ALIGNMENT_NORMALIZERS[5:]
charsmap = base64.b64decode(normalizers[0]["precompiled_charsmap"])
assert all(f"<0x{b:02X}>" in vocab for b in range(256))
merges = [m if isinstance(m, str) else " ".join(m) for m in tokenizer_json["model"]["merges"]]
# The merges are the pairs of each token's two pieces, in the order of the token's id and then of the left piece's
# length, from which the reader makes them for a file of layout 1.
assert merges == [f"{t[:i]} {t[i:]}" for t in tokens for i in range(1, len(t)) if t[:i] in vocab and t[i:] in vocab]

# The text of chunks is joined without spaces for these languages, and for an undetected language when most of its
# letters lie in these ranges of code points, both inclusive (_is_chinese_or_japanese_char()).
unspaced = sorted(processing_cohere_asr_v2._NO_SPACE_LANGS)
source = open(processing_cohere_asr_v2.__file__).read()
body = source[source.index("def _is_chinese_or_japanese_char"):source.index("def _is_chinese_or_japanese_script")]
ranges = [int(x, 16) for pair in re.findall(r"\(0x([0-9A-F]+) <= codepoint <= 0x([0-9A-F]+)\)", body) for x in pair]
assert len(ranges) == 2 * 11 and all(processing_cohere_asr_v2._is_chinese_or_japanese_char(chr(c)) for c in ranges)

# The alignment heads' tokenizer, which encodes the words to time.
alignment = read_json("alignment_tokenizer/tokenizer.json")
assert alignment["model"]["type"] == "BPE" and alignment["pre_tokenizer"] is None
# The alignment tokenizer encodes the text of its special tokens as any other.
assert processor.alignment_tokenizer.split_special_tokens
alignment_normalizers = alignment["normalizer"]["normalizers"]
assert alignment["normalizer"]["type"] == "Sequence" and [
    {k: v for k, v in n.items() if k != "precompiled_charsmap"} for n in alignment_normalizers] == ALIGNMENT_NORMALIZERS
alignment_charsmap = base64.b64decode(alignment_normalizers[4]["precompiled_charsmap"])
alignment_vocab = alignment["model"]["vocab"]
# The head's classes are its ids, some of which no piece has: those are written as empty pieces.
alignment_tokens = [""] * head.vocab_size
assert max(alignment_vocab.values()) < head.vocab_size and "" not in alignment_vocab
for piece, i in alignment_vocab.items():
    alignment_tokens[i] = piece
alignment_merges = [m if isinstance(m, str) else " ".join(m) for m in alignment["model"]["merges"]]
processor_config = read_json("processor_config.json")

# The feature extractor's window, torch.hann_window(win_length, periodic=False), and mel filterbank, both float32.
window = torch.hann_window(extractor.win_length, periodic=False).numpy()
filterbank = extractor.mel_filters.numpy()

label = size_label(sum(int(np.prod(v.shape)) for k, v in sd.items() if not k.startswith("proj_out.")), 0, 0, 0)
path = os.path.join(args.out_dir, naming_convention(None, BASENAME, None, VERSION, label, "f32") + ".gguf")
w = GGUFWriter(path, ARCH, use_temp_file=True)


def add_array(key, values, element):
    """An array with its element type given, not inferred from its first value."""
    w.add_key_value(key, list(values), GGUFValueType.ARRAY, sub_type=element)


repository = f"https://huggingface.co/{pin['repository']}"
w.add_name(args.model)
w.add_organization(pin["repository"].split("/")[0])
w.add_basename(BASENAME)
w.add_size_label(label)
w.add_version(VERSION)
w.add_license(LICENSE)
w.add_source_url(f"{repository}/tree/{pin['revision']}")
w.add_source_repo_url(repository)
w.add_file_type(LlamaFileType.ALL_F32)
w.add_languages(languages)
w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "recognition")
w.add_uint32("speech.sample_rate", extractor.sampling_rate)
w.add_string("speech.language_use", "steers")

p = f"{ARCH}."
w.add_uint32(p + "frontend.n_fft", extractor.n_fft)
w.add_uint32(p + "frontend.hop_length", extractor.hop_length)
w.add_uint32(p + "frontend.n_mels", extractor.feature_size)
w.add_float32(p + "frontend.preemphasis", extractor.preemphasis)
w.add_float32(p + "frontend.log_guard", feature_extraction_cohere_asr.LOG_ZERO_GUARD_VALUE)
w.add_float32(p + "frontend.std_guard", feature_extraction_cohere_asr.EPSILON)
w.add_float32(p + "frontend.dither", extractor.dither)
w.add_uint32(p + "audio.chunk_samples", int(round(extractor.max_audio_clip_s * extractor.sampling_rate)))
w.add_uint32(p + "audio.split_search_samples", int(round(extractor.overlap_chunk_second * extractor.sampling_rate)))
w.add_uint32(p + "audio.split_window_samples", extractor.min_energy_window_samples)
w.add_uint32(p + "encoder.d_model", enc.hidden_size)
w.add_uint32(p + "encoder.num_layers", enc.num_hidden_layers)
w.add_uint32(p + "encoder.num_heads", enc.num_attention_heads)
w.add_uint32(p + "encoder.ffn_dim", enc.intermediate_size)
w.add_uint32(p + "encoder.conv_kernel", enc.conv_kernel_size)
w.add_uint32(p + "encoder.subsampling_factor", enc.subsampling_factor)
w.add_float32(p + "encoder.norm_eps", enc.rms_norm_eps)
w.add_float32(p + "encoder.rope_theta", enc.rope_parameters["rope_theta"])
w.add_float32(p + "encoder.ff_scale", enc.feed_forward_residual_scale)
w.add_uint32(p + "decoder.hidden_size", dec.hidden_size)
w.add_uint32(p + "decoder.num_layers", dec.num_hidden_layers)
w.add_uint32(p + "decoder.num_heads", dec.num_attention_heads)
w.add_uint32(p + "decoder.num_kv_heads", dec.num_key_value_heads)
w.add_uint32(p + "decoder.head_dim", dec.head_dim)
w.add_uint32(p + "decoder.ffn_dim", dec.intermediate_size)
w.add_uint32(p + "decoder.vocab_size", dec.vocab_size)
w.add_float32(p + "decoder.norm_eps", dec.rms_norm_eps)
w.add_float32(p + "decoder.rope_theta", dec.rope_parameters["rope_theta"])
add_array(p + "prompt.prefix_ids", prefix, GGUFValueType.INT32)
add_array(p + "prompt.mode_names", modes, GGUFValueType.STRING)
add_array(p + "prompt.mode_ids", mode_ids, GGUFValueType.INT32)
add_array(p + "prompt.language_ids", language_ids, GGUFValueType.INT32)
w.add_int32(p + "prompt.auto_language_id", auto_id)
w.add_int32(p + "generation.eos_id", generation["eos_token_id"])
# generate()'s max_length counts the prompt with the tokens it writes.
w.add_uint32(p + "generation.max_length", generation["max_length"])
add_array(p + "tokenizer.tokens", tokens, GGUFValueType.STRING)
add_array(p + "tokenizer.special_ids", special_ids, GGUFValueType.INT32)
add_array(p + "tokenizer.merges", merges, GGUFValueType.STRING)
add_array(p + "tokenizer.charsmap", charsmap, GGUFValueType.UINT8)
add_array(p + "output.unspaced_languages", unspaced, GGUFValueType.STRING)
add_array(p + "output.unspaced_ranges", ranges, GGUFValueType.INT32)
w.add_uint32(p + "alignment.word_timestamp_layer", head.word_timestamp_layer)
w.add_uint32(p + "alignment.word_boundary_layer", head.word_boundary_layer)
w.add_uint32(p + "alignment.kernel_size", head.kernel_size)
add_array(p + "alignment.dilations", head.word_boundary_dilations, GGUFValueType.INT32)
w.add_uint32(p + "alignment.window_frames", processor_config["word_boundary_window_frames"])
# The official code computes with the penalty in float64.
w.add_float64(p + "alignment.penalty", processor_config["word_boundary_penalty"])
w.add_uint32(p + "alignment.min_duration_frames", processor_config["word_boundary_min_duration_frames"])
# torch's GroupNorm, whose eps the head's config does not set.
eps = {block.norm.eps for block in model.alignment_head.word_boundary_head.blocks}
assert len(eps) == 1
w.add_float32(p + "alignment.norm_eps", eps.pop())
add_array(p + "alignment.tokenizer.tokens", alignment_tokens, GGUFValueType.STRING)
add_array(p + "alignment.tokenizer.merges", alignment_merges, GGUFValueType.STRING)
add_array(p + "alignment.tokenizer.charsmap", alignment_charsmap, GGUFValueType.UINT8)
add_array(p + "segment.separators", SEGMENT_SEPARATORS, GGUFValueType.STRING)
add_array(p + "segment.breaks", SEGMENT_BREAKS, GGUFValueType.STRING)


def add(name, data):
    w.add_tensor(name, np.ascontiguousarray(data, dtype=np.float32))


def take(key):
    return sd.pop(key)


add("frontend.window", window)
add("frontend.filterbank", filterbank)

e = "model.encoder."
add("sub.conv.0.weight", take(e + "subsampler.layers.0.weight"))
add("sub.conv.0.bias", take(e + "subsampler.layers.0.bias"))
# The subsampler's layers: Conv2d, SiLU, then (depthwise Conv2d, pointwise Conv2d, SiLU) per halving.
for i in range(1, int(np.log2(enc.subsampling_factor))):
    dw, pw = 3 * i - 1, 3 * i
    add(f"sub.conv.{i}.dw.weight", take(e + f"subsampler.layers.{dw}.weight"))
    add(f"sub.conv.{i}.dw.bias", take(e + f"subsampler.layers.{dw}.bias"))
    add(f"sub.conv.{i}.pw.weight", take(e + f"subsampler.layers.{pw}.weight")[:, :, 0, 0])
    add(f"sub.conv.{i}.pw.bias", take(e + f"subsampler.layers.{pw}.bias"))
add("sub.out.weight", take(e + "subsampler.linear.weight"))
add("sub.out.bias", take(e + "subsampler.linear.bias"))

d = enc.hidden_size
for l in range(enc.num_hidden_layers):
    a, o = f"{e}layers.{l}.", f"enc.blk.{l}."
    for ff in ("1", "2"):
        add(o + f"ff{ff}_norm.weight", take(a + f"norm_feed_forward{ff}.weight"))
        for part in ("gate", "up", "down"):
            add(o + f"ff{ff}_{part}.weight", take(a + f"feed_forward{ff}.{part}_proj.weight"))
            add(o + f"ff{ff}_{part}.bias", take(a + f"feed_forward{ff}.{part}_proj.bias"))
    add(o + "attn_norm.weight", take(a + "norm_self_att.weight"))
    for part in ("q", "k", "v"):
        add(o + f"attn_{part}.weight", take(a + f"self_attn.{part}_proj.weight"))
    add(o + "attn_q_norm.weight", take(a + "self_attn.q_norm.weight"))
    add(o + "attn_k_norm.weight", take(a + "self_attn.k_norm.weight"))
    add(o + "attn_out.weight", take(a + "self_attn.o_proj.weight"))
    add(o + "attn_out.bias", take(a + "self_attn.o_proj.bias"))
    add(o + "conv_norm.weight", take(a + "norm_conv.weight"))
    pw1, pw1_bias = take(a + "conv.pointwise_conv1.weight")[:, :, 0], take(a + "conv.pointwise_conv1.bias")
    add(o + "conv_pw1_a.weight", pw1[:d])
    add(o + "conv_pw1_a.bias", pw1_bias[:d])
    add(o + "conv_pw1_gate.weight", pw1[d:])
    add(o + "conv_pw1_gate.bias", pw1_bias[d:])
    bn = a + "conv.norm."
    scale = take(bn + "weight") / np.sqrt(take(bn + "running_var") + model.model.encoder.layers[l].conv.norm.eps)
    add(o + "conv_dw.weight", take(a + "conv.depthwise_conv.weight")[:, 0, :] * scale[:, None])
    add(o + "conv_dw.bias", (take(a + "conv.depthwise_conv.bias") - take(bn + "running_mean")) * scale + take(bn + "bias"))
    sd.pop(bn + "num_batches_tracked", None)
    add(o + "conv_pw2.weight", take(a + "conv.pointwise_conv2.weight")[:, :, 0])
    add(o + "conv_pw2.bias", take(a + "conv.pointwise_conv2.bias"))
add("enc.norm.weight", take(e + "out_norm.weight"))
add("bridge.weight", take("model.multi_modal_projector.linear.weight"))

t = "model.decoder."
embeddings = take(t + "embed_tokens.weight")
assert np.array_equal(embeddings, take("proj_out.weight"))
add("dec.token_embd", embeddings)
for l in range(dec.num_hidden_layers):
    a, o = f"{t}layers.{l}.", f"dec.blk.{l}."
    for source, target in (("input_layernorm", "attn_norm"), ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"),
                           ("self_attn.v_proj", "attn_v"), ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm"),
                           ("self_attn.o_proj", "attn_o"), ("post_attention_layernorm", "cross_norm"),
                           ("encoder_attn.q_proj", "cross_q"), ("encoder_attn.k_proj", "cross_k"), ("encoder_attn.v_proj", "cross_v"),
                           ("encoder_attn.q_norm", "cross_q_norm"), ("encoder_attn.k_norm", "cross_k_norm"),
                           ("encoder_attn.o_proj", "cross_o"), ("final_layernorm", "ffn_norm"), ("mlp.gate_proj", "ffn_gate"),
                           ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down")):
        add(o + target, take(a + source + ".weight"))
add("dec.norm", take(t + "norm.weight"))

h = "alignment_head."
ctc = h + f"word_timestamp_head.{head.word_timestamp_layer}."
add("align.ctc.weight", take(ctc + "weight")[:, :, 0])
add("align.ctc.bias", take(ctc + "bias"))
add("align.enc_proj.weight", take(h + "projector.encoder_projection.weight"))
add("align.enc_proj.bias", take(h + "projector.encoder_projection.bias"))
add("align.subframes", take(h + "projector.subframe_embeddings"))
add("align.mel_proj.weight", take(h + "projector.mel_projection.weight"))
add("align.mel_proj.bias", take(h + "projector.mel_projection.bias"))
for b in range(len(head.word_boundary_dilations)):
    a, o = f"{h}word_boundary_head.blocks.{b}.", f"align.blk.{b}."
    add(o + "norm.weight", take(a + "norm.weight"))
    add(o + "norm.bias", take(a + "norm.bias"))
    add(o + "conv.weight", take(a + "conv.weight"))
    add(o + "conv.bias", take(a + "conv.bias"))
    add(o + "pw.weight", take(a + "pointwise_conv.weight")[:, :, 0])
    add(o + "pw.bias", take(a + "pointwise_conv.bias"))
add("align.out.weight", take(h + "word_boundary_head.classifier.weight")[:, :, 0])
add("align.out.bias", take(h + "word_boundary_head.classifier.bias"))
assert not sd, f"the model holds tensors the converter does not write: {sorted(sd)[:5]}"

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", path)
