# Models

This page lists the models speech.cpp runs, how to name them, where their files are kept, their voices, languages and
licenses.

## The catalog

Each release carries a catalog of models. A command takes a model's name and fetches its file from Hugging Face the
first time. `speech models` prints the same list, with what is already fetched.

| Name | Task | Languages | File the name fetches | Types | Page |
|---|---|---|---|---|---|
| [`qwen3-tts-0.6b`](https://huggingface.co/sakasegawa/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF) | synthesis | de en es fr it ja ko pt ru zh | `Qwen3-TTS-12Hz-0.6B-CustomVoice-Q8_0.gguf`, 1.21 GB | Q8_0 Q6_K Q5_K Q4_K | [Qwen3-TTS](models/qwen3-tts.md) |
| [`qwen3-tts-1.7b`](https://huggingface.co/sakasegawa/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF) | synthesis | de en es fr it ja ko pt ru zh | `Qwen3-TTS-12Hz-1.7B-CustomVoice-Q8_0.gguf`, 2.29 GB | Q8_0 Q6_K Q5_K Q4_K | [Qwen3-TTS](models/qwen3-tts.md) |
| [`irodori-tts-mf`](https://huggingface.co/sakasegawa/Irodori-TTS-v4.1-Small-MF-GGUF) | synthesis | ja | `Irodori-TTS-866M-MF-v4.1-F16.gguf`, 1.92 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Irodori-TTS](models/irodori-tts.md) |
| [`irodori-tts`](https://huggingface.co/sakasegawa/Irodori-TTS-v4.1-Small-GGUF) | synthesis | ja | `Irodori-TTS-859M-v4.1-F16.gguf`, 1.91 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Irodori-TTS](models/irodori-tts.md) |
| [`irodori-tts-large`](https://huggingface.co/sakasegawa/Irodori-TTS-v4-Large-GGUF) | synthesis | ja | `Irodori-TTS-3.4B-v4-Q8_0.gguf`, 3.88 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Irodori-TTS](models/irodori-tts.md) |
| [`irodori-tts-v5`](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) | synthesis | ja | `Irodori-TTS-1.3B-v5-Q8_0.gguf`, 1.66 GB | Q8_0 F16 Q6_K Q5_K Q4_K | [Irodori-TTS](models/irodori-tts.md) |
| [`drama-3`](https://huggingface.co/sakasegawa/drama-3-GGUF) | synthesis | 83 languages | `Drama-35B-A3B-v3-Q4_K.gguf`, 20.8 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Drama 3](models/drama3.md), built with Fish Audio |
| [`qwen3-asr-0.6b`](https://huggingface.co/sakasegawa/Qwen3-ASR-0.6B-GGUF) | recognition | 30 languages | `Qwen3-ASR-0.6B-Q8_0.gguf`, 0.84 GB | Q8_0 Q6_K Q5_K Q4_K | [Qwen3-ASR](models/qwen3-asr.md) |
| [`qwen3-asr-1.7b`](https://huggingface.co/sakasegawa/Qwen3-ASR-1.7B-GGUF) | recognition | 30 languages | `Qwen3-ASR-1.7B-Q8_0.gguf`, 2.18 GB | Q8_0 Q6_K Q5_K Q4_K | [Qwen3-ASR](models/qwen3-asr.md) |
| [`reazonspeech-v2`](https://huggingface.co/sakasegawa/reazonspeech-nemo-v2-GGUF) | recognition | ja | `reazonspeech-nemo-619M-v2-Q8_0.gguf`, 0.66 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [ReazonSpeech](models/reazonspeech.md) |
| [`parakeet-tdt_ctc-0.6b-ja`](https://huggingface.co/sakasegawa/parakeet-tdt_ctc-0.6b-ja-GGUF) | recognition | ja | `parakeet-tdt_ctc-0.6B-ja-Q8_0.gguf`, 0.66 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Parakeet](models/parakeet.md) |
| [`parakeet-tdt-0.6b-v3`](https://huggingface.co/sakasegawa/parakeet-tdt-0.6b-v3-GGUF) | recognition | 25 European languages | `parakeet-tdt-0.6B-v3-F16.gguf`, 1.26 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Parakeet](models/parakeet.md) |
| [`haas-ja-v1.0`](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) | recognition | ja | `Haas-616M-ja-v1.0-Q8_0.gguf`, 0.66 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Haas](models/haas.md) |
| [`parakeet-tdt_ctc-0.6b-ja-dialogue`](https://huggingface.co/sakasegawa/parakeet-tdt_ctc-0.6b-ja-dialogue-GGUF) | recognition | ja | `parakeet-tdt_ctc-0.6B-ja-dialogue-Q8_0.gguf`, 0.66 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Parakeet](models/parakeet.md) |
| [`haas-ja-v1.0-dialogue`](https://huggingface.co/sakasegawa/Haas-ja-v1.0-dialogue-GGUF) | recognition | ja | `Haas-616M-ja-dialogue-v1.0-Q8_0.gguf`, 0.66 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Haas](models/haas.md) |
| [`nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/sakasegawa/nemotron-3.5-asr-streaming-0.6b-GGUF) | recognition | 28 languages | `nemotron-3.5-asr-streaming-0.6B-Q8_0.gguf`, 0.68 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Nemotron 3.5 ASR Streaming](models/nemotron-asr-streaming.md) |
| [`nemotron-3.5-asr-streaming-0.6b-ja-dialogue`](https://huggingface.co/sakasegawa/nemotron-3.5-asr-streaming-0.6b-ja-dialogue-GGUF) | recognition | ja | `nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q8_0.gguf`, 0.68 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Nemotron 3.5 ASR Streaming](models/nemotron-asr-streaming.md) |
| [`nemotron-3.5-transcribe`](https://huggingface.co/sakasegawa/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF) | recognition | 40 languages | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf`, 19.0 GB | F16 Q8_0 IQ4_NL | [Nemotron 3.5 Transcribe](models/nemotron-transcribe.md) |
| [`cohere-transcribe-2.0`](https://huggingface.co/sakasegawa/cohere-transcribe-2.0-GGUF) | recognition | 14 languages | `cohere-transcribe-2.1B-v2.0-Q8_0.gguf`, 2.29 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Cohere Transcribe](models/cohere-transcribe.md) |
| [`cohere-transcribe-2.0-nano`](https://huggingface.co/sakasegawa/cohere-transcribe-2.0-nano-GGUF) | recognition | 14 languages | `cohere-transcribe-456M-v2.0-Q8_0.gguf`, 0.49 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Cohere Transcribe](models/cohere-transcribe.md) |
| [`silero-vad`](https://huggingface.co/sakasegawa/silero-vad-GGUF) | detection | any | `silero-vad-309K-v6.2-F32.gguf`, 1.2 MB | F32 | [Silero VAD](models/silero-vad.md) |
| [`nemotron-3-diarization`](https://huggingface.co/sakasegawa/Nemotron-3-Diarization-GGUF) | diarization | any | `Nemotron-3-Diarization-99M-Q8_0.gguf`, 106 MB | F32 F16 Q8_0 | [Nemotron 3 Diarization](models/nemotron-diarization.md) |
| [`re-use`](https://huggingface.co/sakasegawa/NVIDIA-NemotronLabs-RE-USE-GGUF) | enhancement | any | `NVIDIA-NemotronLabs-RE-USE-10M-F32.gguf`, 38.5 MB | F32 | [RE-USE](models/re-use.md) |
| [`re-use-laughter`](https://huggingface.co/sakasegawa/NVIDIA-NemotronLabs-RE-USE-laughter-GGUF) | enhancement | any | `NVIDIA-NemotronLabs-RE-USE-10M-laughter-F32.gguf`, 38.5 MB | F32 | [RE-USE](models/re-use.md) |
| [`haru-4b`](https://huggingface.co/sakasegawa/Haru-4B-GGUF) | dialogue | de en es fr ja ko pt ru zh | `Haru-4B-F16.gguf`, 10.56 GB | F16 Q8_0 Q6_K Q5_K Q4_K | [Haru](models/haru.md) |
| [`haru-122b-preview`](https://huggingface.co/sakasegawa/Haru-122B-A10B-Preview-GGUF) | dialogue | de en es fr ja ko pt ru zh | `Haru-122B-A10B-Preview-NVFP4.gguf`, 80.08 GB | NVFP4 IQ2_S | [Haru](models/haru.md) |

The smaller types take less memory and are less accurate; each model's page gives the size, memory and accuracy of
every type.

### Which model to start with

No model is chosen for you, since the right one depends on the language. A command that names no model stops and says
which one to start with:

| Task | Model | Languages |
|---|---|---|
| synthesis | `qwen3-tts-0.6b` | de en es fr it ja ko pt ru zh |
| recognition | `reazonspeech-v2` | ja: Japanese with punctuation, recordings of many minutes whole |
| recognition | `qwen3-asr-0.6b` | the 29 other languages of Qwen3-ASR |
| recognition | `parakeet-tdt-0.6b-v3` | bg et hr lt lv mt sk sl uk, the European languages Qwen3-ASR does not recognize |

`speech vad`, `speech diarize`, `speech enhance` and `speech talk` without a model list every model of their task.

## Names

Every subcommand that takes a model takes a file's path, which ends in `.gguf`, or `NAME[:TYPE]`:

- NAME is a name of the catalog, or the Hugging Face repository of its files.
- TYPE is one of the model's types in the table above, in lower case (`q4_k`). Without it, the name means the file the
  table names.

```sh
speech asr qwen3-asr-0.6b meeting.wav                       # Qwen3-ASR-0.6B-Q8_0.gguf
speech asr sakasegawa/Qwen3-ASR-0.6B-GGUF meeting.wav       # the same file, named by its repository
speech asr qwen3-asr-0.6b:q4_k meeting.wav                  # Qwen3-ASR-0.6B-Q4_K.gguf, 0.51 GB
speech serve reazonspeech-v2                                # fetched before the server starts
```

A name or a type that the catalog does not hold is refused, and the message lists what it holds. A release fetches the
files it was checked with, so a file updated on Hugging Face reaches you with the next release.

## Fetching

- A fetch runs the system's curl, so the system's proxies, `https_proxy` among them, and certificates apply.
- It checks the file's size and SHA-256 against the catalog before the file is used.
- A fetch that stops keeps what it has as `<file>.part`, and the same command resumes it.
- Two processes that need the same file take turns: the second waits for the first's fetch, then uses the file.

## Where models are kept

| System | Model folder |
|---|---|
| macOS | `~/Library/Caches/speech.cpp/models` |
| Linux | `$XDG_CACHE_HOME/speech.cpp/models`, or `~/.cache/speech.cpp/models` |
| Windows | `%LOCALAPPDATA%\speech.cpp\models` |

`SPEECH_MODEL_DIR`, an absolute path, replaces the folder. A file is kept by its content, as
`<owner>--<name>/<sha256>/<file>`, so a later release that names the same file uses it as it is. Nothing is removed
automatically: `speech models` marks the files no model of this release names as old, and `speech rm --old` removes
them.

## Voices

A synthesis request needs a `voice`; a conversation takes one or none.

| Model | Voices |
|---|---|
| Qwen3-TTS | the model's nine speakers: `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu` and `vivian`. `speech info qwen3-tts-0.6b` lists each with its language, gender and description; `dylan` (Beijing) and `eric` (Sichuan) speak a Chinese dialect when the language is `zh` or left to the model |
| Irodori-TTS | the voice of a reference recording you add, as a WAVE file or a voice file, or `none`, with which the model chooses a voice ([Voices](models/irodori-tts.md#voices)) |
| Drama 3 | `none`, with which the model chooses a voice for each speaker, or the voices of a voice file made from recordings and their transcripts ([Voices](models/drama3.md#voices)); it takes a voice file, not a WAVE file |
| Haru | the voice of a recording of one speaker you add, as a WAVE file or a voice file, or a voice of its own ([Voices](models/haru.md#voices)) |

A WAVE file is encoded each time it is added; `speech voice` encodes it once into a voice file.

| Entry point | How to add a voice |
|---|---|
| `speech tts`, `speech talk` | `--add-voice NAME=FILE`, repeatable |
| `speech worker` | `--add-voice NAME=FILE`, or the request `add_voice` |
| `speech serve` | `--add-voice NAME=FILE`, or a recording on the page (Irodori-TTS, Haru) |
| C API | `speech_voice_add()` |

A voice's name is case-sensitive, and may be neither a voice of the model nor `none`.

## Languages

- A model's languages are BCP 47 tags: two letters, or three for a language without a two-letter code (`yue`, `fil`).
- A request's `language` is one of them, a region or script of one (`ja-JP`, `zh-Hant`), or `auto`, the default, which
  leaves the choice to the model. Any other language is refused.
- Qwen3-TTS, Qwen3-ASR, Nemotron 3.5 ASR Streaming and Cohere Transcribe are steered by the language, and Haru writes its character card
  in it. The other models only check it against their languages. `silero-vad` has no languages and takes `auto` alone.
- The results of Qwen3-ASR and of `nemotron-3.5-asr-streaming-0.6b` say which language they heard.

## Files on Hugging Face

Each converted repository holds the GGUF files, each with its codec inside, and beside each the same name with `.json`
added: the output of `speech info --json` for the file ([c-api.md](c-api.md#model-information-as-json)), so that a
program can show a model and choose a file without downloading it. The files run in speech.cpp alone.

## Licenses

speech.cpp is under the MIT License. The weights are their authors', under these licenses:

| Models | Authors | License |
|---|---|---|
| `qwen3-tts-0.6b`, `qwen3-tts-1.7b`, `qwen3-asr-0.6b`, `qwen3-asr-1.7b` | the Qwen team | Apache License 2.0 |
| `irodori-tts-mf`, `irodori-tts` | Aratako | MIT License, with the ethical restrictions of their model cards: no voice cloning without consent, no deepfakes or misinformation |
| `irodori-tts-large` | Aratako | Gemma Terms of Use, since its text encoder derives from Google's T5Gemma 2, with the same ethical restrictions |
| `irodori-tts-v5` | Aratako | MIT License, with the ethical restrictions of its model card |
| the codec in the Irodori-TTS files, Semantic-DACVAE-Japanese-32dim | Aratako, from Meta's facebook/dacvae-watermarked | MIT License; Meta's model is under the Apache License 2.0 |
| `drama-3` | Fish Audio | Fish Audio Community License 1.0: research and non-commercial use is free, commercial use is allowed below USD 500,000 of yearly revenue, and a speech or voice-cloning service for others needs a separate license. Built with Fish Audio |
| `reazonspeech-v2` | reazon-research | Apache License 2.0 |
| `parakeet-tdt_ctc-0.6b-ja`, `parakeet-tdt-0.6b-v3` | NVIDIA | CC-BY-4.0 |
| `haas-ja-v1.0` | Third Intelligence | Apache License 2.0 |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | DeNA, from NVIDIA's model | CC-BY-4.0 |
| `haas-ja-v1.0-dialogue` | DeNA, from Third Intelligence's model | Apache License 2.0 |
| `nemotron-3.5-asr-streaming-0.6b`, `nemotron-3.5-transcribe`, `nemotron-3-diarization`, `re-use`, `re-use-laughter` | NVIDIA | OpenMDW License Agreement 1.1 |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | DeNA, from NVIDIA's model | OpenMDW License Agreement 1.1 |
| `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano` | Cohere Labs | Apache License 2.0 |
| `silero-vad` | the Silero Team | MIT License |
| `haru-4b`, `haru-122b-preview` | higurashi-ai | Apache License 2.0 |

Each repository's card has the license's text or link.
