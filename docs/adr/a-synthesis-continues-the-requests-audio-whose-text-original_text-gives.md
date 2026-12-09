# A synthesis continues the request's audio, whose text original_text gives

## Context

Irodori-TTS v5 continues speech it is given with its transcript, as the official runtime's `continuation_wav` and
`original_text`. A caller that speaks a conversation or a long document a reply or a paragraph at a time, as ASIST does,
gets the same voice and way of speaking across its requests only if each request continues the speech before it. The
C API already carries audio for every other task through `speech_request_set_audio()`, and the worker through `chunk`
messages before the line that runs the request.

## Decision

- **The C API takes the preceding audio with `speech_request_set_audio()`** and its transcript with the option
  `original_text`, the official name. A synthesis model declares `original_text` when it continues audio, and one that
  does not refuses the audio as `unsupported`. The audio and the text are given together or not at all.
- **The library brings the audio to the codec's loudness and encodes it**, as the runtime does, at any sample rate.
- **The worker takes the audio as `chunk` messages before the `synthesize`**, which gives their `sample_rate` and the
  `original_text`, as a recognition takes its audio before `transcribe`. A synthesis model that continues no audio
  refuses the first chunk.
- **`speech serve` takes it as `original_audio`, a WAV file as base64, in the JSON of `/v1/audio/speech`**, beside
  `original_text`, and names `original_audio` in its errors.
- **`speech tts` takes it as `--original-audio FILE`** with `--original-text`.
- **Only the first request of a text the tools cut continues the audio**; the later ones are spoken as the tools speak
  any text.

The alternatives were turned down:

- A voice file made of the preceding audio. The audio changes with every request, and a voice is the speaker, not what
  was said.
- An option that holds the audio as a path or as base64 text. Every other task takes its audio through
  `speech_request_set_audio()`, and a path would make the library read files the caller names.
- `continuation_wav` as the name. The C API's audio is samples, not a file.
- Raw PCM in the server's JSON. A WAV file carries its rate, as the transcription endpoint's file does.

## Consequences

`speech_request_set_audio()` serves every task, and a caller tells a model that continues audio by `original_text` in
its options.
