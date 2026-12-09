# Irodori-TTS v5 is a model of the irodori-tts family, whose layout 4 keys say what each file holds

## Context

Irodori-TTS v5-Small keeps v4.1's codec, text backbone, speaker encoder and DiT blocks, and adds: a second ModernBERT-ja
for its captions, a voice caption and a style caption, an encoder of the preceding audio for continuations, a duration
predictor that reads tags (free tags such as `[laughs]` and seven scoped tags such as `<whisper>…</whisper>`), a text
normalization of its own that keeps the tags, and guidance with a scale and a start time per condition, including a
branch without the tags. Its guidance has no joint mode. Its official code at the pinned commit no longer reads v4's
checkpoints. Its request also takes `split_rare_tokens`, which cuts tokens the model rarely saw into smaller ones, and
which the model card does not evaluate.

## Decision

- **v5 is read by the irodori-tts family's reader, engine and sampler**, under the catalog name `irodori-tts-v5`, with
  a reference folder of its own, `reference/irodori-tts-v5/`, since the official code of v4 and v5 differ.
- **Layout 4 adds a key for each part a file may hold**: the caption's own backbone and prefix, the style condition, the
  preceding audio's encoder with its frames and the loudness the runtime brings that audio to, the tags and the text
  normalizer, the duration predictor's scopes and bracket units, whether the last partial patch is padded, whether the
  guidance has the joint mode, and the start times of the caption's, the style's and the tags' guidance. The tensors
  follow from the keys.
- **The upgrade gives a file of layouts 1 to 3 the keys of v4**, so v4's files are read as they are, and v4's converter
  writes layout 4 with the same keys.
- **The options follow the file**: a v5 file declares `voice_caption`, `original_text`, the tags' scale and start, and
  the guidance modes it has, and refuses `joint` as a mode it lacks. A v4 file declares none of these.
- **The tags' options are taken on a text without tags**, since a caller sets them once for every text, but they count
  as guidance only when the text the model reads has tags, as in the runtime.
- **Voice files are shared** by v4 and v5, whose codec is the same.
- **`split_rare_tokens` is not offered** until the model is evaluated with it.

The alternatives were turned down:

- A family of its own for v5. Every shared stage, the voice files and the checks would be kept twice.
- A key for the model's version in place of keys for its parts. A later model that holds some of the parts would need
  the reader changed.
- Refusing the tags' options on a text without tags. A caller would have to look for tags in each text it sends.
- `split_rare_tokens` as an option. A setting the model card does not measure would be offered without knowing what it
  does to the speech.

## Consequences

Every v4 file on users' machines keeps working without a new download, and a v4 file of layout 4 needs this release.
