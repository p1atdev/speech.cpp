"""Runs the official Irodori-TTS v5 on the CPU in float32 and saves the tensors the C++ port is checked against.

usage: uv run python dump.py small <out dir> <text> (<reference.wav>... | --no-ref) [--seed n] [--steps n]
                             [--seconds s | --duration-scale x] [--speed x]
                             [--original-text t (--continuation-wav f | --continuation-latent f.npy)] [request options]

The model runs 40 Euler steps unless --steps says otherwise, with the runtime's default guidance (text 3, speaker 5,
voice 3, style 5 and tags 5, the first two while t >= 0.5 and the others while t >= 0.7), independent unless
--cfg-guidance-mode alternating.

--seconds fixes the length and --duration-scale scales the predicted one; --speed is OpenAI's speed, which
Irodori-TTS-Server divides both by. --no-ref speaks without a reference (speech.cpp's voice none). Several references
are the runtime's ref_wavs, each encoded on its own and joined.

--original-text with --continuation-wav or --continuation-latent makes the request a continuation: the audio of the
original text, a WAVE file the codec encodes (at -16 LUFS, the codec's default) or a latent [frames, 32] in .npy, such
as the dit_x of another dump cut to its frames, and the text is what follows it. The model is conditioned on the
original text and the text joined, and on the most recent history that fits the clip with the target.

The request options are the C API's names in kebab-case, each with the SamplingRequest field it sets: --cfg-scale-text,
--cfg-scale-speaker, --cfg-guidance-mode, --cfg-min-t, --cfg-max-t, --truncation-factor, --rescale-k, --rescale-sigma,
--speaker-uncond-mode, --sway-coeff, --speaker-kv-scale, --speaker-kv-min-t, --speaker-kv-max-layers,
--voice-caption, --cfg-scale-voice-caption, --cfg-min-t-voice-caption, --instructions (the style caption),
--cfg-scale-instructions, --cfg-min-t-instructions, --cfg-scale-tag, --cfg-min-t-tag, --keep-tail,
--tail-window-size, --tail-std-threshold and --tail-mean-threshold. meta.json keeps the ones given under the C API's
names in "options", and a check takes the model's default for the others.

runtime.synthesize() runs once with its stages wrapped, so what is saved is what it computed; the finer stages are
then recomputed from those inputs and asserted to give the same. Writes <out dir>/*.npy and meta.json:

  input_ids              the tokens the model is conditioned on (the original text and the text), <s> first, [N]
  text_layers            the text backbone's hidden states: embeddings then each layer, [26, N, 768]
  text_backbone          the backbone's final output, [N, 768]
  text_state             the text condition, [N, 512]
  untagged_ids           with tags and their guidance: the tokens without the tags, [N']
  untagged_state         their text condition, [N', 512]
  caption_ids            with a voice caption: "Voice: " and the caption's tokens, <s> first, [C]
  caption_layers         the caption backbone's hidden states on them, [26, C, 768]
  caption_state          the voice condition, [C, 512]
  style_ids              with instructions: "Style: " and the style caption's tokens, <s> first, [Y]
  style_state            the style condition, [Y, 512]
  ref_wav, ref_wav_normalized, ref_encoder, ref_latent
                         one reference as read, at -16 LUFS, the codec encoder's output and the latent (several joined)
  speaker_encoded        the speaker encoder's output on the latent in patches of 4, the last padded, [ceil(T / 4), 768]
  speaker_state          after its norm, the masked mean prepended, [1 + ceil(T / 4), 768]
  continuation_wav       a continuation's audio as read, mono at 48 kHz
  continuation_latent    the latent of all of a continuation's audio, [H0, 32]
  prefix_latent          the history the DiT is conditioned on, the most recent frames that fit, [H, 32]
  prefix_encoded         the prefix encoder's output on it in patches of 4, [ceil(H / 4), 768]
  prefix_state           after its norm, [ceil(H / 4), 768]
  duration_ids           the tokens the duration predictor reads: the text's alone, [M]
  duration_token_frames  the frames of each of them, [M]
  duration_log_frames    log(1 + their sum), [1]
  noise                  the sampler's draw of noise, before a truncation factor scales it, [S, 32]
  speaker_noise, speaker_uncond
                         with speaker_uncond_mode noise: the draw after it, and the branch without the speaker
  dit_t                  each step's time, [steps]
  dit_branches           the DiT output of each branch of the guided steps, one step after another, the branch with
                         every condition first, [rows, S, 32]; meta.json's "branches" names, step by step, the condition
                         each other branch leaves out (text, speaker, voice, style, or tag for the text without its tags)
  dit_velocity           the velocity of each step after guidance and rescaling, [steps, S, 32]
  dit_x                  the latent after each step, [steps, S, 32]
  dit_step0_blocks       each DiT block's output in the first step, [12, branches, S, 1280]
  dit_cond               the timestep condition of each step, [steps, 3840]
  decode_latent          what the codec decodes: a continuation's last second of history, then the latent, [D, 32]
  codec_in, codec_conv_in, codec_block{0..3}
                         the decoder's stages on it
  wav                    the decoded audio, the history's second included, [D * 1920]
  audio                  what synthesize() returned, without the history and trimmed at the tail
"""

import argparse
import json
import os

import numpy as np
import torch
from irodori_tts import inference_runtime as ir
from irodori_tts import rf
from irodori_tts.codec import DACVAECodec
from irodori_tts.layers import masked_mean, patch_sequence_with_mask
from irodori_tts.text_normalization import normalize_text

from pins import CODE, CODEC, MODELS, model_files, snapshot

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(MODELS))
parser.add_argument("out_dir")
parser.add_argument("text")
parser.add_argument("references", nargs="*")
parser.add_argument("--no-ref", action="store_true")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int)
parser.add_argument("--seconds", type=float, default=0.0)
parser.add_argument("--duration-scale", type=float, default=1.0)
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--original-text")
parser.add_argument("--continuation-wav")
parser.add_argument("--continuation-latent")
# The request options, by the C API's names, with the SamplingRequest field each sets.
RF_OPTIONS = {"cfg_scale_text": (float, "cfg_scale_text"), "cfg_scale_speaker": (float, "cfg_scale_speaker"),
              "cfg_guidance_mode": (str, "cfg_guidance_mode"), "cfg_min_t": (float, "cfg_min_t"),
              "cfg_max_t": (float, "cfg_max_t"), "truncation_factor": (float, "truncation_factor"),
              "rescale_k": (float, "rescale_k"), "rescale_sigma": (float, "rescale_sigma"),
              "speaker_uncond_mode": (str, "speaker_uncond_mode"), "sway_coeff": (float, "sway_coeff"),
              "speaker_kv_scale": (float, "speaker_kv_scale"), "speaker_kv_min_t": (float, "speaker_kv_min_t"),
              "speaker_kv_max_layers": (int, "speaker_kv_max_layers"),
              "cfg_scale_voice_caption": (float, "cfg_scale_voice"), "cfg_min_t_voice_caption": (float, "cfg_min_t_voice"),
              "cfg_scale_instructions": (float, "cfg_scale_style"), "cfg_min_t_instructions": (float, "cfg_min_t_style"),
              "cfg_scale_tag": (float, "cfg_scale_tag"), "cfg_min_t_tag": (float, "cfg_min_t_tag")}
OPTIONS = {**RF_OPTIONS, "tail_window_size": (int, "tail_window_size"), "tail_std_threshold": (float, "tail_std_threshold"),
           "tail_mean_threshold": (float, "tail_mean_threshold"), "instructions": (str, "style_caption"),
           "voice_caption": (str, "voice_caption")}
for name, (kind, _) in OPTIONS.items():
    parser.add_argument("--" + name.replace("_", "-"), type=kind)
parser.add_argument("--keep-tail", action="store_true")
args = parser.parse_args()
assert not (args.seconds > 0 and args.duration_scale != 1.0), "give --seconds or --duration-scale, not both"
assert bool(args.references) + args.no_ref == 1, "give references or --no-ref"
assert bool(args.original_text) == bool(args.continuation_wav or args.continuation_latent), "a continuation takes --original-text and its audio"
assert not (args.continuation_wav and args.continuation_latent), "give --continuation-wav or --continuation-latent, not both"
options = {name: getattr(args, name) for name in OPTIONS if getattr(args, name) is not None}
if args.keep_tail:
    options["keep_tail"] = True
os.makedirs(args.out_dir, exist_ok=True)
torch.set_grad_enabled(False)

ir.SilentCipherWatermarker._load_backend = staticmethod(lambda **_: None)
runtime = ir.InferenceRuntime.from_key(
    ir.RuntimeKey(
        checkpoint=os.path.join(model_files(args.model), "model.safetensors"),
        model_device="cpu",
        codec_repo=os.path.join(snapshot(CODEC), "weights.pth"),
        codec_device="cpu",
    )
)
model, codec = runtime.model, runtime.codec
assert not runtime.watermarker.ready
saved = {}


def save(name, tensor):
    array = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    saved[name] = array.astype(np.int32 if array.dtype.kind in "iub" else np.float32)


def wrap(owner, name, record):
    original = getattr(owner, name)

    def wrapper(*a, **k):
        out = original(*a, **k)
        record(a, k, out)
        return out

    setattr(owner, name, wrapper)


calls = {"conditions": [], "untagged": [], "prefix": [], "duration": [], "velocity": [], "normalized": [], "encode": [], "decode": []}
normalize_loudness = DACVAECodec._normalize_loudness
DACVAECodec._normalize_loudness = staticmethod(
    lambda *a, **k: calls["normalized"].append(normalize_loudness(*a, **k)) or calls["normalized"][-1])
wrap(codec, "encode_waveform", lambda a, k, out: calls["encode"].append((a[0], out)))
wrap(model, "encode_conditions", lambda a, k, out: calls["conditions"].append((a[0], k, out)))
wrap(model, "encode_untagged_text", lambda a, k, out: calls["untagged"].append((a, out)))
wrap(model, "encode_prefix", lambda a, k, out: calls["prefix"].append((a, out)))
wrap(model, "duration_log_frames", lambda a, k, out: calls["duration"].append((a, out)))


def record_velocity(a, k, out):
    # The sampler scales a request's speaker keys and values in place and restores them at speaker_kv_min_t, so the
    # first call's are copied for its blocks to be computed again below.
    context = k.get("context_kv")
    if not calls["velocity"] and context is not None:
        k = dict(k, context_kv=[tuple(t.clone() for t in layer) for layer in context])
    calls["velocity"].append((a, k, out))


wrap(model, "velocity", record_velocity)
wrap(codec, "decode_latent", lambda a, k, out: calls["decode"].append((a[0], out)))

seconds = args.seconds / args.speed if args.seconds > 0 else None
fields = {OPTIONS[name][1]: value for name, value in options.items() if name != "keep_tail"}
fields["trim_tail"] = not args.keep_tail
if options.get("sway_coeff", 0.0) != 0.0:
    fields["t_schedule_mode"] = "sway"
if len(args.references) == 1:
    fields["ref_wav"] = args.references[0]
elif args.references:
    fields["ref_wavs"] = args.references
if args.original_text:
    fields["original_text"] = args.original_text
    if args.continuation_wav:
        fields["continuation_wav"] = args.continuation_wav
    else:
        latent = torch.from_numpy(np.load(args.continuation_latent).astype(np.float32))
        path = os.path.join(args.out_dir, "continuation.pt")
        torch.save(latent, path)
        fields["continuation_latent"] = path
request = ir.SamplingRequest(text=args.text, seed=args.seed, seconds=seconds, duration_scale=args.duration_scale / args.speed,
                             num_steps=args.steps, **fields)
result = runtime.synthesize(request)
if args.continuation_latent:
    os.remove(fields["continuation_latent"])

# Text: one row, every token valid.
batch, kwargs, conditions = calls["conditions"][-1]
assert kwargs == {"include_prefix": False}
n = int(batch["text_mask"][0].sum())
ids = batch["text_ids"][0, :n]
save("input_ids", ids)
text_backbone = model.pretrained_text_backbone
save("text_backbone", text_backbone(batch["text_ids"], batch["text_mask"])[0, :n])
layers = text_backbone.backbone(input_ids=ids[None], attention_mask=torch.ones(1, n, dtype=torch.long),
                                output_hidden_states=True, return_dict=True).hidden_states
save("text_layers", torch.stack([h[0] for h in layers]))
assert torch.equal(model.encode_text(batch["text_ids"], batch["text_mask"])[0, :n], conditions.text[0, :n])
save("text_state", conditions.text[0, :n])

# The captions: each in the caption backbone with its own projector and norm, masked whole when there is none.
caption_backbone = model.pretrained_caption_backbone
for name, state, projector, norm, option in (("caption", conditions.voice, model.caption_encoder, model.caption_norm, "voice_caption"),
                                             ("style", conditions.style, model.style_encoder, model.style_norm, "instructions")):
    key = "voice" if name == "caption" else "style"
    mask = batch[key + "_mask"][0]
    assert bool(mask.any()) == bool(options.get(option, "").strip())
    if not mask.any():
        continue
    c = int(mask.sum())
    caption_ids = batch[key + "_ids"][0, :c]
    save(name + "_ids", caption_ids)
    if name == "caption":
        hidden = caption_backbone.backbone(input_ids=caption_ids[None], attention_mask=torch.ones(1, c, dtype=torch.long),
                                           output_hidden_states=True, return_dict=True).hidden_states
        save("caption_layers", torch.stack([h[0] for h in hidden]))
    recomputed = norm(model._encode_tokens(projector, caption_backbone, batch[key + "_ids"], batch[key + "_mask"]))[0, :c]
    assert torch.equal(recomputed, state[0, :c])
    save(name + "_state", state[0, :c])

# The text without its tags, for the tag branch of the guidance.
untagged = None
if calls["untagged"]:
    (_, untagged_ids, untagged_mask, rows), (_, untagged_state, state_mask) = calls["untagged"][-1]
    u = int(untagged_mask[0].sum())
    save("untagged_ids", untagged_ids[0, :u])
    save("untagged_state", untagged_state[0, :u])
    untagged = untagged_state[0, :u]

# Reference: loudness, the DACVAE encoder, the speaker encoder. Without a reference the runtime encodes a masked zero
# latent of one patch, which the port leaves out.
references = [(wav, out) for wav, out in calls["encode"]][: len(args.references)]
if args.references:
    latent = torch.cat([out for _, out in references], dim=1)
    if len(args.references) == 1:
        wav_in, _ = references[0]
        save("ref_wav", wav_in.reshape(-1))
        processed = calls["normalized"][0]
        save("ref_wav_normalized", processed)
        encoded = codec.model.encoder(codec.model._pad(processed.reshape(1, 1, -1)))
        assert torch.equal(codec.model.quantizer.in_proj(encoded).chunk(2, dim=1)[0].transpose(1, 2), latent)
        save("ref_encoder", encoded[0])
    save("ref_latent", latent[0])
    patched, patch_mask = patch_sequence_with_mask(latent, torch.ones(latent.shape[:2], dtype=torch.bool), model.cfg.speaker_patch_size)
    speaker_encoded = model.speaker_encoder(patched, patch_mask)
    save("speaker_encoded", speaker_encoded[0])
    save("speaker_state", conditions.speaker[0])
else:
    assert not bool(conditions.speaker_mask.any())

# The continuation: its whole latent, the history that fits, and the prefix encoder on it.
(history, history_mask), (prefix_state, prefix_mask, prefix_positions, target_start) = calls["prefix"][-1]
history_frames = int(history_mask[0].sum())
if args.original_text:
    if args.continuation_wav:
        wav_in, whole = calls["encode"][-1]
        save("continuation_wav", wav_in.reshape(-1))
        save("continuation_latent", whole[0])
    else:
        save("continuation_latent", np.load(args.continuation_latent))
    save("prefix_latent", history[0, :history_frames])
    patched, patch_mask = patch_sequence_with_mask(history, history_mask, model.cfg.prefix_patch_size)
    save("prefix_encoded", model.prefix_encoder(patched, patch_mask)[0])
    save("prefix_state", prefix_state[0])
    assert torch.equal(prefix_positions[0], torch.arange(prefix_state.shape[1]) * model.cfg.prefix_patch_size)
else:
    assert history_frames == 0 and not bool(prefix_mask.any())
assert int(target_start[0]) == history_frames

# The duration predictor, on the text alone, and each of its tokens' frames.
if calls["duration"]:
    (duration_conditions, duration_ids), log_frames = calls["duration"][-1]
    mask = duration_conditions.text_mask[0]
    save("duration_ids", duration_ids[0, : int(mask.sum())])
    predictor = model.duration_predictor
    inputs = dict(text_mask=duration_conditions.text_mask, text_ids=duration_ids, speaker_state=duration_conditions.speaker,
                  has_speaker=duration_conditions.speaker_mask.any(1),
                  voice_vec=masked_mean(duration_conditions.voice, duration_conditions.voice_mask),
                  style_vec=masked_mean(duration_conditions.style, duration_conditions.style_mask))
    frames = predictor.token_frames(duration_conditions.text, **inputs)[0, : int(mask.sum())]
    assert torch.allclose(torch.log1p(frames.sum()), log_frames[0], rtol=1e-5, atol=1e-5)
    save("duration_token_frames", frames)
    save("duration_log_frames", log_frames)

# Sampling. Each call of the DiT is one step's batch of branches (independent guidance) or one branch (alternating
# guidance, or a step without guidance); the calls are regrouped by their time.
steps = []
for a, k, out in calls["velocity"]:
    x, t = a[0], a[1]
    if steps and bool(steps[-1][0][0][1][0] == t[0]):
        steps[-1].append((a, k, out))
    else:
        steps.append([(a, k, out)])
full = steps[0][0][0][2]


def branch_name(row, c):
    """The condition the branch of `row` in the batch of conditions `c` leaves out, or None for the full branch."""
    names = []
    if not bool(c.text_mask[row].any()):
        names.append("text")
    elif c.text.shape[1] != full.text.shape[1] or not torch.equal(c.text[row], full.text[0]):
        names.append("tag")
    if bool(full.speaker_mask[0].any()) and (not bool(c.speaker_mask[row].any()) or not torch.equal(c.speaker[row], full.speaker[0])):
        names.append("speaker")
    for name in ("voice", "style"):
        if bool(getattr(full, name + "_mask")[0].any()) and not bool(getattr(c, name + "_mask")[row].any()):
            names.append(name)
    assert len(names) <= 1, names
    return names[0] if names else None


first = steps[0][0][0][0][0:1]
S = first.shape[1]
rng = torch.Generator(device="cpu").manual_seed(args.seed)
noise = torch.randn((1, S, model.cfg.latent_dim), generator=rng)
truncation = request.truncation_factor
assert torch.equal(noise * float(truncation) if truncation is not None else noise, first)
save("noise", noise[0])
if str(request.speaker_uncond_mode).strip().lower() == "noise" and bool(full.speaker_mask.any()):
    # The runtime scales the noise by the spread of the request's own speaker condition, not of the packed batch, which
    # holds the noise's branch too.
    speaker_noise = torch.randn(conditions.speaker.shape, generator=rng)
    uncond = speaker_noise * conditions.speaker.std().clamp_min(1e-6)
    packed = steps[0][0][0][2]
    rows = [row for row in range(packed.speaker.shape[0]) if branch_name(row, packed) == "speaker"]
    assert all(torch.equal(packed.speaker[row, : uncond.shape[1]], uncond[0]) for row in rows), "the speaker noise is not the runtime's"
    save("speaker_noise", speaker_noise[0])
    save("speaker_uncond", uncond[0])

plan_guidance, _, _ = ir.resolve_guidance(request, is_meanflow=False, uses_speaker=bool(args.references), num_steps=len(steps))
times = [float(group[0][0][1][0]) for group in steps]
scales = {name: float(getattr(plan_guidance, "scale_" + name)) for name in ("text", "speaker", "voice", "style")}
tag_coefs = rf._tag_coefficients(plan_guidance, scales["text"] if scales["text"] > 0 else 0.0, times)
save("dit_t", torch.tensor(times))
velocities, branches, branch_names, xs = [], [], [], []
x = first
for i, group in enumerate(steps):
    assert torch.equal(group[0][0][0][0:1], x)
    outs, names = [], []
    for a, k, out in group:
        c = a[2]
        for row in range(out.shape[0]):
            outs.append(out[row : row + 1])
            names.append(branch_name(row, c))
    assert names[0] is None and None not in names[1:]
    v = outs[0]
    for name, branch in zip(names[1:], outs[1:]):
        v = v + (tag_coefs[i] if name == "tag" else scales[name]) * (outs[0] - branch)
    if len(outs) > 1:
        branches.append(torch.cat(outs))
        branch_names.append(names[1:])
    if request.rescale_k is not None:
        v = rf.temporal_score_rescale(v, x, times[i], float(request.rescale_k), float(request.rescale_sigma))
    t_next = times[i + 1] if i + 1 < len(times) else 0.0
    x = x + v * (t_next - times[i])
    velocities.append(v)
    xs.append(x[0])
if branches:
    save("dit_branches", torch.cat(branches))
save("dit_velocity", torch.cat(velocities))
save("dit_x", torch.stack(xs))
save("dit_cond", torch.stack([model._timestep_condition(torch.tensor([t]), None, torch.float32)[0, 0] for t in times]))
blocks = []
hooks = [b.register_forward_hook(lambda m, a, out: blocks.append(out)) for b in model.blocks]
(a0, k0, out0) = steps[0][0]
again = model.velocity(*a0, **k0)
for h in hooks:
    h.remove()
assert torch.equal(again, out0)
save("dit_step0_blocks", torch.stack(blocks))

# Codec: the decoder's stages on what it decodes.
z, audio = calls["decode"][-1]
save("decode_latent", z[0])
dac = codec.model
h = dac.quantizer.out_proj(z.transpose(1, 2))
save("codec_in", h[0])
h = dac.decoder.model[0](h)
save("codec_conv_in", h[0])
for i, block in enumerate(dac.decoder.model[1:]):
    h = block(h)
    save(f"codec_block{i}", h[0])
h = dac.decoder.watermark(h)
assert torch.equal(h, audio)
save("wav", audio.reshape(-1))
save("audio", result.audio.reshape(-1))

for name, array in saved.items():
    np.save(os.path.join(args.out_dir, f"{name}.npy"), array)
meta = {
    "code": CODE, "model": MODELS[args.model], "codec": CODEC, "seed": args.seed,
    "text": args.text, "normalized_text": normalize_text(args.text, preserve_tags=True).strip(), "tokens": n,
    "original_text": args.original_text,
    "reference": None if args.no_ref else (os.path.basename(args.references[0]) if len(args.references) == 1
                                           else [os.path.basename(r) for r in args.references]),
    "embedding": False,
    "continuation": None if not args.original_text else os.path.basename(args.continuation_wav or args.continuation_latent),
    "history_frames": history_frames,
    "seconds": args.seconds, "duration_scale": args.duration_scale, "speed": args.speed,
    "steps": len(steps), "options": options, "branches": branch_names,
    "latent_frames": int(xs[-1].shape[0]), "audio_samples": int(result.audio.shape[-1]),
    "messages": result.messages,
}
json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in meta.items() if k not in ("code", "messages")}, ensure_ascii=False))
