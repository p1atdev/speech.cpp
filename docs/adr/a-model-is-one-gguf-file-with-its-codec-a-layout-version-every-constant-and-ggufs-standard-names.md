# A model is one GGUF file with its codec, a layout version, every constant and GGUF's standard names

## Context

A synthesis model such as Qwen3-TTS or Irodori-TTS needs a codec beside it, and a pair of files that nothing checks can
be the wrong pair. A reader must tell a file of an earlier form from a broken one, and must not run a file with
arithmetic its converter did not mean: CrispASR makes every key optional with a default, and its `xscaling`, added as
"true when absent", ran published files with the wrong arithmetic for five months. audio.cpp embeds the official
configuration and keeps the defaults of what it leaves out in its C++.

A model's constants come from its checkpoint's configuration or, where it gives none, from the official code, and the
two can disagree: Qwen3-TTS's checkpoint gives `max_new_tokens` 8192, where the official package falls back to 2048 for
a checkpoint without `generation_config.json`.

The GGUF specification (ggml's `docs/gguf.md`) has standard keys for a model's identity and languages, and a convention
for naming a file from them. Tools that read GGUF metadata, Hugging Face's file viewer among them, show these keys and
read these names.

## Decision

- **One file per model, codec included, holding every constant**, which the converter takes from the checkpoint, or
  from the official code where the checkpoint has none. Qwen3-TTS's longest speech is the checkpoint's 8192 frames.
- **A layout version.** `speech.layout` gives the version of the family's layout, and `speech.requires` the first
  release that reads the file, by its layout, its weight type and the types of its tensors. A reader refuses a file
  without `speech.layout`, and refuses a file of a newer layout or of a type it does not know, naming that release. A
  family brings an earlier layout up to the current one in one function, and the rest of its reader knows only the
  current layout.
- **Keys are required and typed, and the tensors follow from them**, so that nothing is used because it happens to be
  there.
- **The identity is in the specification's `general.` keys, and the file is named by its convention**
  (`Qwen3-TTS-12Hz-0.6B-CustomVoice-Q8_0.gguf`). The specification has no key for a revision, so `general.source.url`
  holds `<general.source.repo_url>/tree/<revision>`. A size the model's name does not give is counted from the tensors
  as gguf-py counts them, and `general.file_type` names the type that holds most of the tensors' bytes. Qwen3-TTS
  reads its size label where the official code reads `tts_model_size`
  ([instructions](the-option-instructions-carries-qwen3-tts-instruct-and-irodori-tts-caption-of-how-to-speak.md)).
- **Every other key is under `speech.`** when any family can have it, and under the architecture's name when it is the
  family's own. A key nothing reads is not written.

How the file holds the languages and how a voice file binds to the codec have records of their own
([languages](languages-are-shortest-iso-639-codes-in-the-file-and-bcp-47-tags-in-requests.md),
[voice files](an-irodori-tts-voice-file-holds-codec-latents-bound-to-the-codec-or-an-embedding-bound-to-its-model.md)).

The alternatives were turned down:

- Two files, the model naming its codec and the reader checking it. It removes the wrong pair but keeps two downloads
  and two paths everywhere.
- Optional keys with defaults in the reader. A key a converter forgot and a file from before the key existed look the
  same, as CrispASR's `xscaling` showed.
- The official configuration embedded in the file. The C++ would still hold the defaults of what it leaves out.
- Keys of speech.cpp's own for the identity, alone or beside the specification's. Tools would not show them, and beside
  the specification's they would hold one fact twice.
- The revision in a key of speech.cpp's own. It would be the one identity key that tools do not show, where the URL of
  the revision is a standard key already.

## Consequences

The model information carries the identity, so that a program can show it without parsing the file's name. The
standard names do not make the files run anywhere but in speech.cpp, as each repository's card says.
