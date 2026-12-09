# Cohere Transcribe times its words with its two alignment heads as align_word_timestamps() does, and its text as tokenizers reads it

## Context

Cohere Transcribe 2.0 and its nano model time words with two heads on the encoder: a CTC head on one block's output,
whose frames are the encoder's (80 ms), and a word boundary head on a later block's output and the log-mel features,
which scores a word's start and end on every 10 ms frame. The model card calls `generate(return_alignment_logits=True)`,
then `CohereAsrV2Processor.align_word_timestamps()` with the text of each chunk. That function splits the text into
words (the main tokenizer's tokens for Japanese and Chinese, and for a detected language written mostly in their
characters), gives each word the labels of a second tokenizer after `NFKC` and `casefold()`, force-aligns the labels on
the CTC head's frames with torchaudio's `forced_align()`, and places each word's start and end near those frames by a
dynamic program over the boundary head's scores. A chunk is timed on its own frames, and its times are shifted by the
lengths of the chunks before it. Words without labels, such as punctuation, get no time. A chunk whose labels need more
frames than it has, even with each frame split in two, gets no times and an error; a chunk on which no placement keeps
the words long enough gets the CTC head's times and an error.

The card also offers the CTC head's times alone (80 ms), which the vLLM integration serves, and the alignment of a
transcript the caller already has.

The text runs through the tokenizers library 0.23.3: the main tokenizer's `Precompiled` normalizer (SentencePiece's
`nmt_nfkc` map), which replaces a grapheme of unicode-segmentation 1.13.3 (Unicode 17.0) by the map's shortest prefix of
it and otherwise each character; the second tokenizer's regular expressions, which Oniguruma 6.9.10 matches with the
classes of Unicode 16.0; and BPE with byte fallback. `NFKC` and `casefold()` are Python 3.12's, Unicode 15.0. The main
tokenizer's checkpoint lists its merges, which are the pairs of each token's two pieces in the order of the token's id
and then of the left piece's length.

## Decision

- **The option `timestamps` gives the times `align_word_timestamps()` gives** for the text of each chunk, with the word
  boundary head, every stage computed as the official code computes it: the heads on the encoder's own blocks, the
  labels as the tokenizers library makes them, torchaudio's alignment in float32, and the placement in float64 with the
  file's penalty in float64. The chunks' times are shifted by their float32 durations and rounded as Python's
  `round(x, 2)` rounds them, as the official result is.
- **A token of the result is a word the official code times**, its text the word's place in the result's text with the
  spaces before it, the separator of two chunks included, and the characters after it that have no time, such as
  punctuation. Words that start at the same character, the byte pieces of one character, are one token. Segments end
  at the file's `segment.separators` where a word ends and after the file's `segment.breaks`, NeMo's marks, as the
  other recognition families end them.
- **A chunk that cannot be timed leaves the whole result untimed**, its text the recognition's, with the reason; so does
  a text with no word to time. A chunk on which no placement is found keeps the CTC head's times, as the official
  result does, and the log warns.
- **The heads run only for a request with `timestamps`.** A request without it computes what it computed before.
- **The file holds each tokenizer as the code runs it.** Layout 2 adds the main tokenizer's merges and character map,
  holds the alignment tokenizer's character map in place of the JSON of its normalizer, the penalty in float64, the
  eps of the boundary head's GroupNorms, and the segment marks. The rest of each normalizer is fixed in the code: the
  converter checks the checkpoint's against it, and the upgrade of a file of layout 1 takes the character map out of
  a JSON that must match it. The upgrade makes the merges from the tokens, the pairs of each token's two pieces in the
  order of the token's id and then of the left piece's length, which the converter checks against the checkpoint's.
- The CTC head's times alone and the alignment of a given transcript are not offered.

The alternatives were turned down:

- Times from the decoder's cross-attention, as Whisper's are found. The model has heads trained for times, and the
  official code reads them.
- The CTC head's times alone. They are 80 ms apart, and the card times words with both heads.
- Words from the ids the decoder wrote. The official code tokenizes the text again, which can split it otherwise.
- The `Precompiled` map applied to each character, or the regular expressions with the classes of the Unicode version
  of Python. Each gives other labels than the tokenizers library for some text.
- A regular expression engine and a JSON reader of normalizers in the library. The two tokenizers' normalizers are
  fixed, and the code runs them as they stand.
- Times for the other chunks beside one that cannot be timed. The tokens' texts would no longer join into the text.

## Consequences

A request with `timestamps` runs the two heads and the alignment, which add about 35 ms to each 35 s chunk on an Apple
M5, half of it on the GPU and half on the CPU. A recognition of audio spoken faster than one label per 40 ms has no
times. A file of layout 2 needs the release that reads it; the reader takes a file of layout 1 as it is.
