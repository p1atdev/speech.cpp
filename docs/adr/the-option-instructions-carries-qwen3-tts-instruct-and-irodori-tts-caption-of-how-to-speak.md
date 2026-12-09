# The option instructions carries Qwen3-TTS's instruct and Irodori-TTS's caption of how to speak

## Context

Two families take a description in words of how to speak. Qwen3-TTS's official `generate_custom_voice()` takes
`instruct` ("怒った口調で") as a user turn before the prompt, and drops it on a model whose `config.json` gives
`tts_model_size` "0b6", the 0.6B, although the 0.6B's model card shows an example with one. The converter writes
`general.size_label` from `tts_model_size` alone, "0b6" as `0.6B` and "1b7" as `1.7B`.

Irodori-TTS v4.1 is trained with a caption, a sentence that describes the voice and the way of speaking, which the
official runtime takes as `caption`. The runtime always computes it, masking it when there is none, and cuts one past
512 tokens.

Irodori-TTS v5 splits it in two: a voice caption (`voice_caption`), which describes the voice of a request without a
reference, and a style caption (`style_caption`), which describes the way of speaking with any voice. Each has its own
guidance scale and the time it starts.

OpenAI's speech API names the same input `instructions`, which says how to speak. Most requests carry none, and they
should not pay for it.

## Decision

- **One option, `instructions`, OpenAI's name**, a string whose neutral value `""` gives none. A model that takes an
  instruction declares the option, and any other refuses a value other than `""` as `unsupported`. Drama 3 takes none,
  since its cues are written in the text where they act
  ([the record of Drama 3's requests](drama3-requests-sample-with-the-model-cards-settings-and-write-speakers-and-cues-in-the-text.md)).
- **A Qwen3-TTS file takes it unless its size label is `0.6B`**, as the official code decides from `tts_model_size`,
  which outweighs the 0.6B's model card. The instruction takes positions of the talker that the text would otherwise
  have, so a text and an instruction together beyond the longest text are refused, naming `instructions`.
- **An Irodori-TTS v4 file that holds the caption's encoder takes it as the caption**, and an RF file the caption's
  guidance scale as `cfg_scale_instructions`.
- **An Irodori-TTS v5 file takes it as the style caption**, with `cfg_scale_instructions` and `cfg_min_t_instructions`,
  and the voice caption as an option of its own, `voice_caption`, with `cfg_scale_voice_caption` and
  `cfg_min_t_voice_caption`. A voice caption describes the voice of `voice none` alone, so a request with a reference
  that gives one is refused, naming `voice_caption`. The file's keys keep the runtime's name, `irodori-tts.caption.*`, since they are
  facts of the model. A request without a caption computes nothing of it, so that its graph is the one a file without
  the caption builds. A caption past the file's longest is refused as `out_of_range`, naming `instructions`.

The alternatives were turned down:

- v5's voice caption as `instructions`. OpenAI's `instructions` says how to speak, which is the style caption, and a
  voice caption with a reference's voice has no effect.
- The official names, `instruct`, `caption` and `style_caption`. OpenAI's clients send `instructions`, an OpenAI client would send
  `caption` in `extra_body` and have its own `instructions` refused, and one input would have a name per family.
- A key of a new layout that says whether a Qwen3-TTS model takes an instruction. Every published file would be
  converted and uploaded again for a fact the size label already holds, and the file would hold it twice.
- Taking the instruction on the 0.6B, or taking it and dropping it as the official code does. The first runs the model
  in a way its official code never does; the second is a silent fallback.
- Computing the caption always and masking it when there is none, as the runtime does. Every request would pay for a
  ModernBERT pass and the DiT's extra keys for nothing.
- Cutting a long caption as the runtime does. The caller would get speech that follows part of what it asked.

## Consequences

The Qwen3-TTS 1.7B files take instructions and the 0.6B files refuse them, so `general.size_label`, which otherwise only
describes a model, decides it. An Irodori-TTS file without the caption's encoder, such as one of layout 1, refuses
instructions, naming what it lacks. A caption costs an Irodori-TTS request a ModernBERT pass and the DiT's extra keys,
and with RF a fourth branch at each guided step; `measure/irodori-caption-timing.py` measures it.
