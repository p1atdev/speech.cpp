# Irodori-TTS v5 speaks a long text in one request, its first sentence alone and the rest continuing the speech before it

## Context

Irodori-TTS v5 speaks up to 60 s in one pass, a clip of 60 s that its preceding audio shares. It is trained to continue
speech: given the latent of the audio before it and that audio's transcript, it speaks a new text in the same voice and
way of speaking. The official runtime takes the preceding audio as `continuation_wav` with its transcript as
`original_text`, keeps as much of its most recent audio as fits the clip beside the new speech, and predicts the new
speech's length from the new text alone.

Measured with the official runtime on six paragraphs of speech-bench's Japanese prompts, two voices and two seeds, heard
by Qwen3-ASR 1.7B (M5, MPS, December 2026), with the CER that accepts other spellings:

| How the paragraph is spoken | CER |
|---|---|
| in one pass | 0.26% |
| a sentence at a time, each pass on its own | 0.16%, the voice of `voice none` changing at each sentence |
| a sentence at a time, each continuing the last, the length from the new text | 7.65% |
| the first sentence, then the rest continuing it, the length from the new text | 1.76% |
| the first sentence, then the rest continuing it, the length below | 0.26% |

A continuation whose length comes from the new text alone is too short: the model pauses at the join and speaks a little
slower, so a sentence runs out of time, its end is spoken at the start of the next pass, and the last sentence is never
spoken. A fixed factor of 1.3 on that length spoke every word but one sentence's end and stretched the pauses from
0.46 s to 1.15 s, since the model fills the length it is given.

## Decision

- **The library speaks a text of any length in one request**, so that every caller of the C API gets it, not only the
  tools.
- **The first sentence is spoken alone**, so that its audio passes on before the rest is made, and the rest continues
  it: in one pass if its speech fits a continuation's longest (the clip less the frames the target keeps for the
  history), otherwise in pieces of at most 30 s, so that each continues at least 30 s of the speech before it. A text
  of one sentence is one pass.
- **A continuation's length is the context's**: the frames the duration predictor gives the preceding text and the new
  text together, less those it gives the preceding text alone, scaled by the request's `speed` and `duration_scale`.
- **A text is cut only between sentences, and never inside a scoped tag** such as `<whisper>…</whisper>`, whose
  sentences stay in one piece.
- **Every piece is planned before any audio is made**, since the lengths depend on the text alone, and **every pass
  takes the request's seed**, so that the seed repeats the whole text.
- **The whole text, with any original text, must fit the text encoder's tokens**, since a continuation reads them
  together.
- This holds for a file with the preceding audio's encoder, a length the library predicts and no fixed noise. A request
  with `seconds` speaks its text in one pass of that length.

The alternatives were turned down:

- The whole text in one pass up to 60 s. Its first audio would come only after the whole text's pass.
- A sentence at a time, each pass on its own, as the tools speak v4. `voice none` changes voice at each sentence.
- A sentence at a time, each continuing the last. Each join loses a little of the sentence's end; with the context's
  length, `voice none` still lost words (3.99%).
- The new text's own length, as the official runtime predicts it, or that length times a fixed factor. The first drops
  sentences without a word, and the second slows the speech.
- Cutting in the tools, as for v4. A caller of the C API would have to rebuild the chaining.

## Consequences

The tools give v5 the whole text: its longest request is 60 s, so `speech tts` and `speech serve` do not speak it a
sentence at a time. A v5 request reports one seed and one stop for all its passes, and its first audio comes after the
first sentence's pass.
