# Cohere Transcribe

This page describes speech.cpp's port of Cohere Labs' [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
a FastConformer encoder with a Transformer decoder, which writes speech in 14 languages, with punctuation and capitals,
word for word or without fillers.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `cohere-transcribe-2.0` | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | ar de el en es fr it ja ko nl pl pt vi zh | `cohere-transcribe-2.1B-v2.0-Q8_0.gguf`, 2.29 GB |
| `cohere-transcribe-2.0-nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | ar de el en es fr it ja ko nl pl pt vi zh | `cohere-transcribe-456M-v2.0-Q8_0.gguf`, 0.49 GB |

```sh
speech asr cohere-transcribe-2.0 --language ja meeting.wav                  # Japanese, forced
speech asr cohere-transcribe-2.0 meeting.wav                                # the language left to the model
speech asr cohere-transcribe-2.0 --transcript-mode clean meeting.wav        # without fillers and repetitions
speech asr cohere-transcribe-2.0 --timestamps --format json meeting.wav    # each word with its times
speech asr cohere-transcribe-2.0-nano --vad silero-vad --format json lecture.wav
speech serve cohere-transcribe-2.0 silero-vad                              # POST /v1/audio/transcriptions
```

## What it does

- It writes the text transformers' implementation writes with greedy decoding, as the model card runs it.
- Its languages are `ar` `de` `el` `en` `es` `fr` `it` `ja` `ko` `nl` `pl` `pt` `vi` `zh`. Forced, the language is
  the result's language. Left to the model (`auto`), the model finds the language itself and the result names none.
  The model card finds a forced language more accurate on clips shorter than 4 s.
- It writes up to 506 tokens for each chunk of the audio ([Long audio](#long-audio)); a chunk that reaches them stops
  there, and the request says `model_limit`.
- With `timestamps`, each word gets the start and end, to 10 ms, that the model's two alignment heads give it in the
  official implementation. Japanese and Chinese, and a text left to the model that is mostly in their characters, are
  timed a token of the model's tokenizer at a time. A word with no letter or number, such as a punctuation mark, or a
  character the tokenizer spells in bytes, has no time of its own and belongs to the word before it.
- Speech too fast for the alignment head's 80 ms frames has no times; the result says why (`untimed`).

Not supported: the times of the CTC head alone, 80 ms apart; the timing of a transcript given with the audio; and
streaming.

## Long audio

Audio over 30 s is cut as the official processor cuts it: into chunks of up to 35 s, each ending at the quietest
0.1 s of its last 5 s. Each chunk is recognized alone and the texts are joined, without spaces for Japanese and Chinese,
and, with the language left to the model, where most of the text's letters are Chinese characters or kana.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | one of the 14 languages, which then steers the model, or `auto`, which lets it find the language |
| `transcript_mode` | `verbatim` | `verbatim` keeps fillers and repetitions; `clean` leaves them out |
| `timestamps` | `false` | give each token its start and end in seconds, to 10 ms, and segments. A token is a timed word with the spaces before it and the marks after it, so the tokens joined are the text. A segment ends at a full stop, a question mark or an exclamation mark, and after 。？！ |

## Accuracy

Every stage is checked against transformers' tensors on FLEURS clips from the model's repository: one Japanese clip
forced, one left to the model, an English clip in `clean`, and three recordings of 46 to 70 s joined from them, which
the model cuts into two or three chunks. The chunks of long audio are the official ones, sample for sample, and the
features with their dither the official features.

| Check | Result |
|---|---|
| both models, the 6 requests, on the CPU of an Apple M5 in F32 | the official ids and text on all six |
| both models, the 6 requests, on the M5's CPU in F16 and on Metal in F32, F16 and Q8_0 | the official text on all six |
| both models, the 6 requests, on the M5's CPU in Q8_0 | the official text on all six with `cohere-transcribe-2.0-nano`, and on four with `cohere-transcribe-2.0`, which writes a name another way on the other two (ロスB for ロスビー) |
| `cohere-transcribe-2.0-nano` in F32 and `cohere-transcribe-2.0` in F16, the 6 requests, on Vulkan on an RTX 2080 | the official text on all six |
| the times of both models' words in the 6 requests, against the official alignment | the official values at every step from the official heads' outputs; from the audio, the official times of all 619 and 618 words on the CPU in F32, and of all but one word of each model on Metal in F16, which ends 0.08 s away; in Q8_0, up to one word in ten moves, by up to 0.32 s |

A few frames of the encoder's output move far with any rounding of its activations, in transformers' own code as well,
which is where a text in another type can part from the official one.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole with the language set to `ja`, and scored with jacer 1.2.0, each set's CER weighted by its hours.
transformers' implementation of the same models, in bfloat16 on an NVIDIA L40S, gives 5.74% (3.51%) and 7.87% (4.88%);
most of what parts `cohere-transcribe-2.0-nano` from it is one JVNV utterance, in which the port repeats a syllable
until the chunk's 506 tokens end.

The CER on asr-ja-bench of the file each name fetches, with the CER that accepts other spellings of the same words in
parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `cohere-transcribe-2.0` | 5.73% (3.50%) |
| `cohere-transcribe-2.0-nano` | 8.02% (5.02%) |

## Weight types

Each model comes in five types; `NAME:TYPE` fetches one (`speech asr cohere-transcribe-2.0:q4_k`). A type holds the
matrices of the linear layers and the token embeddings; the convolution kernels, norms and biases stay F32.

The CER is on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the slash; the
memory is the process's peak on the M5, whose GPU shares it, the VRAM the video memory in use on the RTX 2080, and the
RTFx the seconds of audio over the seconds they took, on FLEURS' Japanese test split, so that larger is faster:

| Model | Type | File | CER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `cohere-transcribe-2.0` | F16 | 4.30 GB | 5.75% / 3.51% | 4.21 GiB | 4.16 GiB | 37.5 / 13.1 |
| `cohere-transcribe-2.0` | Q8_0 | 2.29 GB | 5.73% / 3.50% | 2.33 GiB | 2.29 GiB | 45.7 / 13.2 |
| `cohere-transcribe-2.0` | Q6_K | 1.78 GB | 5.77% / 3.51% | 1.85 GiB | 1.81 GiB | 46.0 / 14.5 |
| `cohere-transcribe-2.0` | Q5_K | 1.49 GB | 5.75% / 3.52% | 1.58 GiB | 1.54 GiB | 47.5 / 13.9 |
| `cohere-transcribe-2.0` | Q4_K | 1.22 GB | 5.77% / 3.54% | 1.33 GiB | 1.29 GiB | 52.5 / 15.0 |
| `cohere-transcribe-2.0-nano` | F16 | 0.92 GB | 8.01% / 5.02% | 1.02 GiB | 1.00 GiB | 79.9 / 35.9 |
| `cohere-transcribe-2.0-nano` | Q8_0 | 0.49 GB | 8.02% / 5.02% | 0.63 GiB | 0.61 GiB | 104.0 / 37.2 |
| `cohere-transcribe-2.0-nano` | Q6_K | 0.38 GB | 7.75% / 4.75% | 0.52 GiB | 0.50 GiB | 107.2 / 27.8 |
| `cohere-transcribe-2.0-nano` | Q5_K | 0.32 GB | 7.70% / 4.84% | 0.46 GiB | 0.45 GiB | 112.4 / 37.0 |
| `cohere-transcribe-2.0-nano` | Q4_K | 0.27 GB | 8.76% / 5.72% | 0.40 GiB | 0.40 GiB | 120.8 / 37.9 |

## Speed

speech-bench, on the 650 utterances of FLEURS' Japanese test split, one at a time, with the file each name fetches:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `cohere-transcribe-2.0` | Apple M5 | 0.187 s | 0.284 s | 45.7 |
| `cohere-transcribe-2.0` | RTX 2080 | 0.325 s | 0.389 s | 13.2 |
| `cohere-transcribe-2.0-nano` | Apple M5 | 0.085 s | 0.123 s | 104.0 |
| `cohere-transcribe-2.0-nano` | RTX 2080 | 0.159 s | 0.215 s | 37.2 |

On the same utterances, transformers' implementation on the M5's GPU in bfloat16 takes 0.493 s and 0.281 s at the p50,
with RTFx 18.0 and 30.7, and a peak of 12.9 GiB and 8.6 GiB of memory.
