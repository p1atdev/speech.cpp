# On a model whose request speaks less than a minute, speech tts and speech serve speak a text a sentence at a time, and the worker cuts a text refused as too long

## Context

A synthesis request of the library speaks one text. Irodori-TTS v4 speaks at most 30 s in a request and refuses a text
whose speech it predicts to last longer
([the record of speed and length](a-synthesis-sets-speed-and-length-only-where-the-model-can-and-reports-its-seed-and-stop.md)),
and a few sentences pass that. Qwen3-TTS speaks up to 655 s and Drama 3 up to 95 s a chunk, so a paragraph is one
request, and Irodori-TTS v5 speaks a text of any length in one request, each piece continuing the speech before it. An OpenAI client sends `/v1/audio/speech` a paragraph or more, and `speech tts` takes a whole text, while ASIST,
through the worker, cuts its replies into sentences itself; yet a sentence of ASIST's can still be refused, as 226
characters of Japanese were predicted at 33.0 s in one of its voices (2026-10-09). Irodori-TTS-Server cuts every input
of 80 characters or more at its punctuation and joins the audio directly, which leaves 0.15 s between sentences in the
voice none, where one request pauses about 1.1 s.

## Decision

- **The tools split, in `tools/common`, for `speech tts`, `speech serve` and the worker alike**; the library's request
  stays one text.
- **A model whose longest request is under 60 s speaks a text of several sentences one sentence at a time** in
  `speech tts` and `speech serve`. The longest request is the upper bound of its `seconds` or `max_seconds` option from
  the model information, so no family is told by its name: Irodori-TTS v4 speaks by sentence, and Qwen3-TTS, Drama 3
  and Irodori-TTS v5, whose longest is 60 s, read a text whole, their prosody running across the sentences.
- **The worker speaks a text as one request, since its caller chose the text**, and on such a model cuts it only where
  the library refuses it as too long, so that a text it spoke whole sounds the same and one the library refuses is
  spoken.
- **A text the library refuses as too long is cut and spoken in pieces**: after its sentences, then after its commas,
  then at its spaces. A piece with no place to cut that is still refused fails the whole text, naming the piece, since
  a cut inside a word reads wrongly.
- **Every request takes the same model, voice and options, and one seed**: the seed given, or the one the first
  request drew, so that the seed repeats the whole text. The first request that stops other than complete ends the
  text with its stop.
- **The audio passes on as it is made**, and each join after a sentence is topped up with zeros to at least 0.9 s of
  silence, measured on the audio, between the pauses of one request in the voice none and in a voice of a reference.

The alternatives were turned down:

- Putting consecutive sentences together into one request as long as they fit the model's tokens. Irodori-TTS's 256
  tokens hold about 110 s of speech, which it refuses.
- Cutting every model's text into sentences. Qwen3-TTS would lose its prosody across a paragraph, and a text it reads
  whole would sound otherwise than one request of it.
- Speaking the worker's texts a sentence at a time. A text the worker spoke as one request would sound otherwise, with
  no option asking for it.
- Leaving a refused text to the worker's caller, which would have to rebuild these cuts.
- Telling the models that speak by sentence by their family. A family added with a short request would read a
  paragraph whole and be refused.
- Putting a refused sentence's pieces together as long as they fit. Whether a text fits is known only by running it.
- A fixed pause at each join, or joining directly as Irodori-TTS-Server does. The silence a request leaves differs by
  voice, so a fixed pause leaves one voice about 0.7 s off, and a direct join runs sentences together.

## Consequences

`speech serve` speaks an `input` of any length on Irodori-TTS v4, its first audio after the first sentence's, and
`speech tts` does the same and reports how many requests a text took. A text of several sentences on Irodori-TTS v4 sounds
otherwise than one request of it would. The worker answers a text it cut with one `end` for all its pieces, whose
`samples` count the pauses at the joins.
