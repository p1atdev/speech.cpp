"""Runs Cohere Transcribe 2.0 through transformers' own implementation on the CPU in float32 and dumps each stage.

usage: uv run python dump.py <cohere-transcribe-2.0|cohere-transcribe-2.0-nano> [case ...]

Writes out/<model>/<case>/ for each case of CASES (all of them when none is named): meta.json with the request, the
chunks the feature extractor cut and the text, and for the audio and each chunk k:

- audio.npy: the request's audio, mono float32 at 16 kHz, and text.txt, the text decode() gives;
- chunk<k>.noise.npy: the dither's normal draws for the chunk, torch.randn() seeded with its length;
- chunk<k>.features.npy [frames, mels]: the log-mel features of the chunk, its padding frames dropped;
- chunk<k>.subsampled.npy [frames', d_model], chunk<k>.layer<l>.npy for the layers of LAYERS, chunk<k>.encoded.npy
  (after the final norm) and chunk<k>.bridged.npy (projected to the decoder's width): the encoder's stages, its
  padding frames dropped;
- chunk<k>.ids.npy: the decoder's prompt and the ids generate() wrote after it, the end token included;
- chunk<k>.logits.npy [steps, vocab]: the logits of each id written, teacher-forced on the prompt and the ids before it;
- chunk<k>.ctc_logits.npy [frames', classes] and chunk<k>.boundary_logits.npy [frames, 2]: the logits of the word
  timestamp (CTC) head and of the word boundary head on the chunk's frames, which generate() returns with
  return_alignment_logits=True.

meta.json also holds, for each chunk, what align_word_timestamps() computes from its text: the words with their CTC
labels, the label of each frame that torchaudio's forced_align() chose and the spans merge_tokens() made of them, each
word's span on the spectrogram frames and its times from the CTC head alone, and its times with the word boundary head;
and the timestamps align_word_timestamps() returns for the whole audio, with the chunks' times shifted as it shifts them.

The official entry point runs once, processor.apply_transcription_request() and model.generate() as the model card
calls them, with the stages captured by hooks; the logits are computed again from the captured encoder output and
checked to give the same ids.
"""

import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import forced_align, merge_tokens
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from pins import MODELS, snapshot

HERE = os.path.dirname(os.path.abspath(__file__))

# The FLEURS test clips of each checkpoint's tests folder; a long case joins several of them, each after the one before,
# past the 30 s from which the feature extractor cuts the audio into chunks.
CLIP = {
    "ja1": "ja_jp-1744__row_000641.wav",
    "ja2": "ja_jp-1961__row_000592.wav",
    "en1": "en_us-1671__row_000110.wav",
    "en2": "en_us-1852__row_000300.wav",
}
CASES = {
    "ja": {"clips": ["ja1"], "language": "ja", "transcript_mode": "verbatim"},
    "ja-auto": {"clips": ["ja2"], "language": None, "transcript_mode": "verbatim"},
    "en-clean": {"clips": ["en2"], "language": "en", "transcript_mode": "clean"},
    "ja-long": {"clips": ["ja1", "ja2", "ja1", "ja2"], "language": "ja", "transcript_mode": "verbatim"},
    "ja-long-auto": {"clips": ["ja2", "ja1", "ja2"], "language": None, "transcript_mode": "verbatim"},
    "en-long": {"clips": ["en1", "en2", "en1"], "language": "en", "transcript_mode": "verbatim"},
}

torch.manual_seed(0)
torch.set_grad_enabled(False)

name = sys.argv[1]
pin = MODELS[name]
folder = snapshot(pin)
processor = AutoProcessor.from_pretrained(folder)
model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, dtype=torch.float32, attn_implementation="sdpa").eval()
encoder = model.model.encoder
layers = encoder.config.num_hidden_layers
heads = model.config.alignment_head_config
LAYERS = sorted({0, layers // 2 - 1, layers - 1, heads.word_timestamp_layer, heads.word_boundary_layer})


def clip(key):
    samples, rate = sf.read(os.path.join(folder, "tests", "audio", CLIP[key]), dtype="float32")
    assert rate == 16000 and samples.ndim == 1
    return samples


def align(text, language, row, alignment_logits, attention_mask):
    """
    What CohereAsrV2Processor._align_row() computes for one chunk, step by step, checked to give what it gives: the
    words with their labels, the path of forced_align(), the label spans, and the words' times from the CTC head and
    with the word boundary head, in seconds from the chunk's start.
    """
    blank = processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token)
    frames = -(-int(attention_mask[row].sum()) // processor.subsampling_factor)
    words, labels, repeats = processor._alignment_targets(text, language)
    out = {"words": [[w, l] for w, l in words], "split": None, "path": [], "spans": [], "ctc": [], "timed": [], "error": None}
    expected = processor._align_row(text, language, row, alignment_logits, attention_mask)
    if not labels:
        assert expected == ([], [], None)
        return out
    split = next((parts for parts in (1, 2) if frames * parts >= len(labels) + repeats), None)
    out["split"] = split
    if split is None:
        out["error"] = expected[2]
        return out
    log_probs = alignment_logits.word_timestamp_logits[row, :frames].detach().float().log_softmax(-1).cpu()
    if split > 1:
        log_probs = log_probs.repeat_interleave(split, dim=0)
    path, scores = forced_align(log_probs[None], torch.tensor([labels]), blank=blank)
    step = processor.subsampling_factor // split
    spans = [(s.start * step, s.end * step) for s in merge_tokens(path[0], scores[0], blank=blank)]
    hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
    length = int(attention_mask[row].sum())
    it = iter(spans)
    for word, word_labels in words:
        word_spans = [next(it) for _ in word_labels]
        if word_spans:
            out["ctc"].append([word, word_spans[0][0] * hop, min(word_spans[-1][1], length) * hop])
    timed, error = processor._time_words(words, spans, [row], alignment_logits, attention_mask)
    assert (timed, [], error) == expected, "the steps give other times than _align_row()"
    out.update(path=path[0].tolist(), spans=spans, timed=[list(t) for t in timed], error=error)
    return out


captured = {}


def keep(key):
    def hook(module, inputs, output):
        captured[key] = (output[0] if isinstance(output, tuple) else output).detach().clone()
    return hook


encoder.subsampler.register_forward_hook(keep("subsampled"))
for l in LAYERS:
    encoder.layers[l].register_forward_hook(keep(f"layer{l}"))
encoder.out_norm.register_forward_hook(keep("encoded"))
model.model.multi_modal_projector.register_forward_hook(keep("bridged"))

for case in sys.argv[2:] or CASES:
    spec = CASES[case]
    out = os.path.join(HERE, "out", name, case)
    os.makedirs(out, exist_ok=True)
    samples = np.concatenate([clip(key) for key in spec["clips"]])
    inputs = processor.apply_transcription_request(samples, language=spec["language"], transcript_mode=spec["transcript_mode"])
    chunk_index = inputs["audio_chunk_index"]
    captured.clear()
    outputs = model.generate(**inputs, return_alignment_logits=True)
    generated, alignment_logits = outputs.sequences, outputs.alignment_logits
    text = processor.decode(generated, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
    chunk_texts = processor.decode(generated, skip_special_tokens=True)
    np.save(os.path.join(out, "audio.npy"), samples)
    with open(os.path.join(out, "text.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    feature_frames = inputs["attention_mask"].sum(-1).tolist()
    encoded_frames = model.model.encoder._get_subsampling_output_length(inputs["attention_mask"].sum(-1)).tolist()
    prompt = inputs["decoder_input_ids"]
    # The teacher-forced passes below run the projector again, which the hooks would capture.
    stages = dict(captured)
    chunk_lengths = [len(c) for c in processor.feature_extractor._split_audio_chunks_energy(torch.from_numpy(samples))] \
        if len(chunk_index) > 1 else [len(samples)]
    chunks = []
    for k in range(len(chunk_index)):
        f, e = feature_frames[k], encoded_frames[k]
        np.save(os.path.join(out, f"chunk{k}.features.npy"), inputs["input_features"][k, :f].numpy())
        # The dither's normal draws, which _apply_dither() seeds with the chunk's length.
        n = chunk_lengths[k]
        np.save(os.path.join(out, f"chunk{k}.noise.npy"), torch.randn(n, generator=torch.Generator().manual_seed(n)).numpy())
        for key in ["subsampled"] + [f"layer{l}" for l in LAYERS] + ["encoded", "bridged"]:
            np.save(os.path.join(out, f"chunk{k}.{key}.npy"), stages[key][k, :e].numpy())
        ids = generated[k].tolist()
        # generate() pads a finished row with the pad token after its end token until every row ends.
        end = ids.index(model.config.eos_token_id) + 1 if model.config.eos_token_id in ids else len(ids)
        ids = ids[:end]
        np.save(os.path.join(out, f"chunk{k}.ids.npy"), np.array(ids, dtype=np.int32))
        # The logits of each id written, teacher-forced on the chunk's own frames, which give the ids generate() wrote.
        n_prompt = prompt.shape[1]
        logits = model(
            encoder_outputs=(stages["encoded"][k:k + 1, :e],),
            attention_mask=None,
            decoder_input_ids=torch.tensor([ids[:-1]]),
        ).logits[0, n_prompt - 1:]
        assert logits.argmax(-1).tolist() == ids[n_prompt:], f"{case} chunk {k}: the teacher-forced logits give other ids"
        np.save(os.path.join(out, f"chunk{k}.logits.npy"), logits.numpy())
        np.save(os.path.join(out, f"chunk{k}.ctc_logits.npy"), np.ascontiguousarray(alignment_logits.word_timestamp_logits[k, :e].numpy()))
        np.save(os.path.join(out, f"chunk{k}.boundary_logits.npy"), np.ascontiguousarray(alignment_logits.word_boundary_logits[k, :f].numpy()))
        chunks.append({"feature_frames": f, "encoded_frames": e, "prompt": prompt[k].tolist(), "text": chunk_texts[k],
                       "samples": None, "alignment": align(chunk_texts[k], spec["language"], k, alignment_logits, inputs["attention_mask"])})
    timestamps = processor.align_word_timestamps(chunk_texts, alignment_logits, inputs["attention_mask"], language=spec["language"],
                                                 audio_chunk_index=chunk_index)[0]
    shifted = [w for c in chunks for w in c["alignment"]["timed"]]
    assert len(shifted) == len(timestamps["chunks"]) and all(
        w["text"] == t[0] for w, t in zip(timestamps["chunks"], shifted)), f"{case}: the words differ from align_word_timestamps()'s"
    # The feature extractor's chunks as sample ranges, computed as it computes them.
    extractor = processor.feature_extractor
    if len(chunk_index) > 1:
        cut = extractor._split_audio_chunks_energy(torch.from_numpy(samples))
        starts = np.cumsum([0] + [len(c) for c in cut])
        for k in range(len(chunks)):
            chunks[k]["samples"] = [int(starts[k]), int(starts[k + 1])]
    else:
        chunks[0]["samples"] = [0, len(samples)]
    meta = {"model": name, "repository": pin["repository"], "revision": pin["revision"], "case": case,
            "language": spec["language"], "transcript_mode": spec["transcript_mode"], "clips": [CLIP[k] for k in spec["clips"]],
            "sample_rate": 16000, "samples": len(samples), "layers": LAYERS, "chunks": chunks, "text": text,
            "timestamps": {"words": [[w["text"], *w["timestamp"]] for w in timestamps["chunks"]],
                           "unaligned_words": timestamps["unaligned_words"], "alignment_error": timestamps["alignment_error"]}}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(case, len(samples) / 16000, "s,", len(chunks), "chunks:", text)
