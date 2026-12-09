# Cohere Transcribe 2.0 runs checked against transformers with its dither, cuts audio at quiet points every 35 s, and takes transcript_mode

## Context

Cohere Transcribe 2.0 (2B) and its nano model (450M) are a FastConformer encoder with RoPE, per-head RMSNorm, SwiGLU
and RMSNorm, a bridge, and a Transformer decoder with grouped-query self-attention and cross-attention. Cohere
publishes them for transformers' `cohere_asr_v2`, for vLLM and for NeMo, from which the files were exported. The model
card's tests list where transformers and NeMo disagree: transformers' feature extractor adds its dither at inference,
a normal draw seeded with the length of each chunk, and NeMo does not.

The processor cuts audio over 30 s into chunks of up to 35 s, each ending at the quietest 0.1 s of its last 5 s, and
joins the chunks' texts, without a space for Japanese and Chinese. The decoder's prompt names a language or
`<|unklang|>`, under which the model detects the language and writes none, and a transcript mode, verbatim or clean.
Two heads on the encoder time words, with a second tokenizer whose normalizer the timing needs.

## Decision

- speech.cpp runs both models as one family, checked against transformers' `cohere_asr_v2` on the CPU in float32, the
  card's own entry point (`apply_transcription_request()`, `generate()` and `decode()`).
- The features include the dither as transformers computes it: torch's CPU `randn()` seeded with the chunk's length,
  drawn again in C++, so that the features and the text are transformers'.
- Long audio is cut and joined as the processor does it.
- Decoding is greedy, as the card runs `generate()`, to the 512 tokens of the checkpoint's `max_length`, prompt
  included; a chunk that reaches it reports the model's limit.
- The request takes `language`, a language of the model or auto, and `transcript_mode`, verbatim by default. A forced
  language is the result's language; auto gives none, since the model writes none.
- The file keeps both alignment heads and their tokenizer, with which the model times words.

The alternatives were turned down:

- NeMo as the reference. It is not the code the card runs, and its features differ from transformers' by the dither.
- Features without the dither. They are NeMo's, not those of the code the card runs.
- Dropping the alignment heads from the file. Offering word times would then need every file again.

## Consequences

On an x86 build of PyTorch with AVX2, `randn()` vectorizes the draws, whose last bits may differ from the scalar draws
of speech.cpp and of PyTorch on arm64.
