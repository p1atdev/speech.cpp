# Server and page

This page describes `speech serve`, which serves speech models over HTTP with a subset of OpenAI's audio API and its
Realtime transcription, holds conversations with a dialogue model over a WebSocket of its own, and has a page on which to
try models.

```
speech serve [MODEL...] [--open] [--host 127.0.0.1] [--port 8080] [--cors-origin ORIGIN|*]...
             [--add-voice NAME=FILE]... [--device NAME] [--threads N] [--no-warmup] [request options]
```

```sh
speech serve --open                                   # the page, without a model until one is picked there
speech serve qwen3-tts-0.6b qwen3-asr-0.6b            # speech and transcriptions
speech serve reazonspeech-v2 silero-vad               # transcriptions, also by the regions where someone speaks
speech serve qwen3-asr-1.7b silero-vad nemotron-3-diarization   # and who speaks in each
speech serve qwen3-asr-1.7b silero-vad re-use         # transcriptions with noise_reduction, and enhancements
speech serve haru-4b --add-voice me=me.wav            # conversations at /v1/dialogue, in the voice of a recording
speech serve irodori-tts-mf --add-voice me=me.voice.gguf --cors-origin http://localhost:5173
speech serve irodori-tts-mf --steps 8 --add-voice me=me.voice.gguf  # 8 steps unless a request sets steps
speech serve qwen3-tts-0.6b qwen3-asr-0.6b --language ja --asr.language auto
```

The server holds at most one model of each task:

| Task | Serves |
|---|---|
| synthesis | `/v1/audio/speech` |
| recognition | `/v1/audio/transcriptions` and `/v1/realtime` |
| detection (`silero-vad`) | `chunking_strategy` in transcriptions and `server_vad` in Realtime sessions |
| diarization (`nemotron-3-diarization`) | `diarized_json` in transcriptions and `diarization` in Realtime sessions |
| enhancement (`re-use`) | `/v1/audio/enhancements`, and `noise_reduction` in transcriptions and Realtime sessions |
| dialogue (`haru-4b`) | `/v1/dialogue` |

It loads the models given, listens once they are ready, and logs to stderr:

```
▁▃▅▇▅▃▁ speech.cpp 0.9.0 · serve

  ✓ Qwen3-TTS-12Hz-0.6B-CustomVoice   synthesis    MTL0   1.30 s
  ✓ Qwen3-ASR-0.6B                    recognition  MTL0   0.27 s

  ♪ Ready at http://127.0.0.1:8080/
    API at http://127.0.0.1:8080/v1; Ctrl-C stops the server

16:59:00  POST /v1/audio/speech            200     voice ryan, seed 8460068737356201: waited 0.000 s, time to first audio 0.045 s, 3.60 s of audio in 0.944 s
16:59:00  GET  /v1/nothing                 404     Invalid URL (GET /v1/nothing).
```

Each request is one line: the time, the method and path, the status (`gone` when the client went away before the
answer, `failed` when the model failed), what it made or the error's message, and, on a server that listens for other
machines, the client's address.

| Option | Meaning |
|---|---|
| `--host ADDRESS` | the address to listen on, 127.0.0.1 unless given |
| `--port N` | the port, 8080 unless given, or 0 for any free one |
| `--open` | open the page in the browser once the server listens; without a MODEL the server starts with none |
| `--cors-origin ORIGIN` | an origin a web page may call the server from, such as `http://localhost:5173`, or `*` for any; repeatable |
| `--add-voice NAME=FILE` | add a voice to the synthesis model and the dialogue model, where given, from a voice file or a WAVE file; repeatable |
| `--device`, `--threads`, `--no-warmup` | as for the worker, for every model the server loads, the page's included, but the detection model, which runs on the CPU with one thread |
| a request option, such as `--steps 8` or `--language ja` | the default of every request that does not set it, for each model given that takes it ([cli.md](cli.md#speech-serve-and-speech-worker)). The detection model's options, such as `--threshold`, replace OpenAI's `server_vad` defaults in `chunking_strategy` and Realtime turn detection |
| `--tts.`, `--asr.`, `--vad.`, `--diarize.`, `--enhance.` or `--talk.` and a request option, such as `--asr.language en` | the same for the synthesis, recognition, detection, diarization, enhancement or dialogue model alone. A model the page loads later keeps its own defaults |

## Access

- The server has no authentication and no TLS. A server reachable from other machines belongs behind a proxy that adds
  them.
- A request from a web page of another origin than the server's own, or one `--cors-origin` allows, is refused with a
  403 (`origin_not_allowed`). curl and scripts send no origin and are not refused.
- The page, with its endpoints that fetch and load models, exists only while the server listens on 127.0.0.1, `::1` or
  `localhost`. Then the page, `/v1/realtime` and `/v1/dialogue` answer only a Host of 127.0.0.1, `localhost` or `[::1]`
  with the server's port; another is a 403 (`host_not_allowed`).
- To use the page from another machine, forward the port with SSH, the same number at both ends
  (`ssh -L 8080:127.0.0.1:8080 host`), and open the printed address in your browser.

## Endpoints

| Endpoint | What it does |
|---|---|
| `GET /health` | answers `{"status":"ok"}` |
| `GET /v1/models` | lists the models held, by task in the order of the table above, as OpenAI's model objects. `id` is the name in the model file, such as `reazonspeech-nemo-v2` for `reazonspeech-v2`. `defaults` holds the request options the command line gave the model (`{}` without any), and `speech` the model information ([c-api.md](c-api.md#model-information-as-json)), which keeps the model's own defaults |
| `GET /v1/models/{id}` | one model; another id is a 404 (`model_not_found`) |
| `POST /v1/audio/speech` | speaks a text, as [OpenAI's create speech](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create) does ([below](#speech)) |
| `POST /v1/audio/transcriptions` | recognizes the speech in a WAV file, as [OpenAI's create transcription](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create) does ([below](#transcriptions)) |
| `POST /v1/audio/enhancements` | speech.cpp's own: removes noise and other degradations from a WAV file ([below](#enhancements)) |
| `GET /v1/realtime` | a WebSocket that transcribes audio as it is sent, as [OpenAI's Realtime transcription](https://developers.openai.com/api/reference/resources/realtime/client-events) does ([below](#realtime-transcription)) |
| `GET /v1/dialogue` | speech.cpp's own: a WebSocket that holds a conversation with the dialogue model ([below](#conversations)) |

- An endpoint of a task the server holds no model of answers a 404 whose message says so. One whose model the page is
  replacing answers a 503 (`model_loading`) with `Retry-After`.
- A `model` member that is not the `id` of the model of its task is a 404 (`model_not_found`). Leaving it out is fine.
- Each model serves one request at a time, in the order they arrive. A client that disconnects stops its request.

## Speech

A speech request is a JSON object:

| Member | Meaning |
|---|---|
| `input` | the text, required |
| `model` | the synthesis model's `id`, or left out |
| `voice` | one of the model's voices, required: a Qwen3-TTS speaker or a voice of `--add-voice` |
| `response_format` | `wav` (the default) or `pcm`. `mp3` (OpenAI's default), `opus`, `aac` and `flac` are refused |
| `stream_format` | `audio` (the default) or `sse`, which needs `pcm` |
| `speed`, `instructions` | OpenAI's members, as the options of the same names |
| `original_audio` | a WAV file as base64: the speech that this speech continues, whose text `original_text` gives, for a model that takes `original_text` (`irodori-tts-v5`) |
| any other option | every option of the vocabulary by its name ([c-api.md](c-api.md#options)), such as `language`, `seed`, `steps` or `temperature`, which the model checks |

- A member speech.cpp does not take is refused rather than ignored, and so is `instructions` for a model that takes
  none, such as `qwen3-tts-0.6b`.
- A request without `seed` gets one drawn, which `X-Speech-Seed` returns. The same request with that seed gives the same
  audio on the same device.
- Irodori-TTS v4 speaks at most 30 s in one request, so an `input` of several sentences is spoken one sentence at a time, as
  `speech tts` does ([cli.md](cli.md#speech-tts)), with the same voice, options and seed and a pause of 0.9 s between
  them. A `pcm` stream sends the first sentence's audio as soon as it is made. A run of text too long for one request,
  with no comma or space to cut it at, is refused (400, `param` `input`).
- `irodori-tts-v5` speaks `input` whole: its first sentence alone, so that a `pcm` stream starts after it, and the rest as
  speech that continues it.
- Qwen3-TTS speaks `input` whole, up to 24565 tokens.

| Response | What it sends |
|---|---|
| `wav` | the whole file, 16-bit mono at the model's rate, once the speech is made, with the headers `X-Sample-Rate`, `X-Speech-Seed` and `X-Speech-Stop` (`complete`, `max_seconds` or `model_limit`) |
| `pcm` | raw 16-bit little-endian mono at the model's rate, `Content-Type: audio/pcm`, streamed as the model makes it, with `X-Sample-Rate` and `X-Speech-Seed`. The headers leave before the speech ends, so they carry no stop reason |
| `pcm` with `stream_format: "sse"` | the same PCM as server-sent events: `{"type":"speech.audio.delta","audio":"<base64 PCM>"}` for each chunk, then `{"type":"speech.audio.done","seed":42,"samples":134400,"stop":"complete"}`, without OpenAI's token usage |

```sh
# A WAV file
curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
    -d '{"input": "明日の東京は晴れです。", "voice": "ono_anna"}' -o out.wav

# PCM played as it arrives; the rate is the X-Sample-Rate header (24000 for Qwen3-TTS, 48000 for Irodori-TTS)
curl -sN http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
    -d '{"input": "明日の東京は晴れです。", "voice": "ono_anna", "response_format": "pcm"}' |
    ffplay -nodisp -autoexit -f s16le -ar 24000 -ch_layout mono -i -
# On Linux with ALSA: ... | aplay -f S16_LE -r 24000 -c 1

# Server-sent events
curl -N http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
    -d '{"input": "明日の東京は晴れです。", "voice": "ono_anna", "response_format": "pcm", "stream_format": "sse"}'
```

From Python with [requests](https://requests.readthedocs.io), streaming PCM into a WAV file as it arrives:

```python
import requests
import wave

with requests.post("http://127.0.0.1:8080/v1/audio/speech",
                   json={"input": "明日の東京は晴れです。", "voice": "ono_anna", "response_format": "pcm"},
                   stream=True) as r:
    r.raise_for_status()
    with wave.open("out.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(r.headers["X-Sample-Rate"]))
        for chunk in r.iter_content(chunk_size=None):
            w.writeframes(chunk)
```

## Transcriptions

A transcription request is a `multipart/form-data` form, as OpenAI's API takes it, of up to 25 MB, OpenAI's limit.

| Member | Meaning |
|---|---|
| `file` | the audio, required: a WAV file, 16-, 24- or 32-bit PCM or 32-bit float at any rate, its channels averaged and resampled to the model's rate. Any other file is refused with a 400 (`param` `file`); convert it first (`ffmpeg -i in.mp3 out.wav`) |
| `model` | the recognition model's `id`, or left out |
| `language` | a tag of one of the model's languages, or `auto` (the default) |
| `prompt` | what the model is told of the audio before it hears it, for a model that takes it (Qwen3-ASR, Nemotron 3.5 Transcribe) |
| `keywords[]` | for a model that takes them (Haas): a word or phrase it listens for and writes as given, one field each, with its readings after "=" (`Haas=ハース,ハウス`) and no line break ([models/haas.md](models/haas.md#a-custom-vocabulary)). `verbose_json` then has no segments, and a granularity is refused |
| `keywords_alpha`, `keywords_guard` | speech.cpp's own: how strongly the keywords are boosted, and whether a change they make is guarded |
| `response_format` | `json` (the default), which answers `{"text":"..."}`; `text`, the text alone as `text/plain`; `verbose_json` (below); or `diarized_json` ([below](#speakers)). `srt` and `vtt` are refused |
| `timestamp_granularities[]` | `segment`, `word` or both, with `verbose_json`; a model that gives no times refuses it |
| `decoding` | speech.cpp's own: `beam` (the default) or `greedy`, for a model that takes it (`reazonspeech-v2`) |
| `transcript_mode` | speech.cpp's own: `verbatim` (the default) or `clean`, without fillers and repetitions, for a model that takes it (Cohere Transcribe) |
| `chunking_strategy` | `auto`, or OpenAI's `server_vad` object: recognize each region where the detection model finds that someone speaks ([below](#by-regions)) |
| `noise_reduction` | speech.cpp's own, named after the Realtime session's member: `near_field` or `far_field`, both of which enhance the file whole with the enhancement model before `chunking_strategy` and the recognition. Left out, the file is recognized as it is. A server without an enhancement model refuses it (400, `param` `noise_reduction`) |

- `verbose_json` answers `{"task":"transcribe","language":…,"duration":…,"text":…,"segments":[{"id":0,"start":…,"end":…,"text":…}]}`.
  `duration` is the file's length in seconds. `language` is the tag of the language Qwen3-ASR heard (`ja`, or `ja,en`
  for a long recording in several); a model that names none leaves it out. `segments` come from a model that gives
  times (ReazonSpeech, Parakeet, Haas, Nemotron 3.5 ASR Streaming, Nemotron 3.5 Transcribe). The granularity `word`
  adds `words`, `[{"word":…,"start":…,"end":…}]`, in which each Japanese or Chinese character is a word of its own. Where Nemotron 3.5
  Transcribe cannot time its text, speech.cpp's own `untimed` says why, and there are neither. Members the recognizers
  have no value for are left out.
- Every answer carries `X-Speech-Stop`: `complete`, or `model_limit` when the model reached the most tokens it writes or
  a loop of them that its guardrail keeps once, with the text written up to there.
- OpenAI's other members (`temperature`, `stream`, `include[]`, `known_speaker_names[]`, `known_speaker_references[]`
  and the rest) are refused with a 400 rather than ignored.

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@utterance.wav -F response_format=text
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=verbose_json
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F language=ja -F prompt="Claude Code、渋谷"
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F decoding=greedy   # reazonspeech-v2
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F chunking_strategy=auto
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav \
    -F 'chunking_strategy[type]=server_vad' -F 'chunking_strategy[silence_duration_ms]=800'
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@street.wav -F noise_reduction=far_field   # with re-use held
```

### By regions

With `chunking_strategy`, the detection model finds where someone speaks in the file, each region is recognized alone,
and the texts are joined in order, as `speech asr --vad` does ([cli.md](cli.md#transcribing-by-regions)). `segments`
have the times of the whole file, and `language` lists the languages heard in order.

`chunking_strategy=auto` takes the defaults below. A `server_vad` object is sent as OpenAI's SDKs send it in a form, one
field per member:

| Field | Default | Meaning |
|---|---|---|
| `chunking_strategy[type]` | | `server_vad`, required with the others |
| `chunking_strategy[threshold]` | 0.5 | the speech probability from which audio counts as speech, 0 to 1 |
| `chunking_strategy[prefix_padding_ms]` | 300 | the audio kept before each region's speech, and after it up to `silence_duration_ms` |
| `chunking_strategy[silence_duration_ms]` | 500 | the silence that ends a region |

- A region is at most 10 s long, cut at its longest silence.
- A `silence_duration_ms` below about 200 ms cuts sentences at their pauses, and a stretch of speech shorter than 250 ms
  between two such cuts is dropped.
- A server without a detection model answers a 400 that says to give it one: `speech serve reazonspeech-v2 silero-vad`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
with open("meeting.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="reazonspeech-nemo-v2", file=f, chunking_strategy="auto").text)
```

### Speakers

With `response_format` `diarized_json` and `chunking_strategy`, the diarization model also finds who speaks when in the
whole file, in its `offline` mode ([models/nemotron-diarization.md](models/nemotron-diarization.md)), and each region is a segment with the
speakers within it:

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=diarized_json -F chunking_strategy=auto
```

```json
{"task":"transcribe","duration":98.012,"text":"...","segments":[
  {"type":"transcript.text.segment","id":"seg_0","start":1.396,"end":7.82,"text":"...","speaker":"A",
   "speakers":[{"speaker":"A","start":1.66,"end":4.07},{"speaker":"A","start":4.41,"end":7.49}]},
  {"type":"transcript.text.segment","id":"seg_1","start":8.276,"end":15.008,"text":"...","speaker":"B",
   "speakers":[{"speaker":"B","start":8.53,"end":14},{"speaker":"A","start":14.5,"end":14.65}]}],
 "usage":{"type":"duration","seconds":98.012}}
```

- Speakers are labeled `A`, `B` and on in the order they first speak in the file, as OpenAI labels speakers it does not
  know. A label does not name a person.
- A segment's `speaker` is the one who speaks the most in its region, or `""` where no one does. speech.cpp's own
  `speakers` gives each speaker's parts of the region, in seconds of the file, two at once where they overlap.
- Without `chunking_strategy` the request is a 400 (`param` `chunking_strategy`). A server without a diarization model
  answers a 400 that says to give it one.

A recognition model that tells who speaks itself, Nemotron 3.5 Transcribe, answers `diarized_json` without a
diarization model, and refuses `chunking_strategy`. It recognizes the whole file, and each of its segments, cut where
the speaker changes or a sentence ends, carries its speaker, labeled the same way, and that speaker alone in
`speakers`. Where it cannot time its text, `segments` is empty and `untimed` says why.

```sh
speech serve nemotron-3.5-transcribe
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=diarized_json
```

## Realtime transcription

`/v1/realtime` speaks OpenAI's Realtime API over a WebSocket, for a transcription session. The client appends audio as
it records it, and the server answers with the text of each utterance, which the client commits itself, or which the
detection model finds with `turn_detection` `server_vad`. OpenAI's client connects to it by its base URL alone:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
with client.realtime.connect(model="reazonspeech-nemo-v2") as connection:
    connection.session.update(session={"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": 24000}, "transcription": {"language": "ja"}, "turn_detection": None}}})
    pcm = open("utterance.raw", "rb").read()   # 16-bit little-endian mono PCM at 24000 Hz
    connection.input_audio_buffer.append(audio=base64.b64encode(pcm).decode())
    connection.input_audio_buffer.commit()
    for event in connection:
        if event.type == "conversation.item.input_audio_transcription.completed":
            print(event.transcript)
            break
```

The address is `ws://127.0.0.1:8080/v1/realtime`, with `?model=` the recognition model's `id` or nothing. The session
transcribes with the recognition model held, and starts with `turn_detection` `null`: the client commits each
utterance.

| Client event | What it does |
|---|---|
| `session.update` | sets the session ([below](#session-update)) |
| `input_audio_buffer.append` | adds `audio`, base64 of 16-bit little-endian mono PCM at 24000 Hz |
| `input_audio_buffer.commit` | transcribes the buffer: what was appended since the last commit or clear |
| `input_audio_buffer.clear` | drops the buffer |

| Server event | When |
|---|---|
| `session.created`, `session.updated` | on connecting, and after each `session.update`, with the whole configuration |
| `input_audio_buffer.speech_started` | with `server_vad`, once speech has begun and lasted long enough to be kept, with `audio_start_ms` and the `item_id` of the utterance |
| `input_audio_buffer.speech_stopped` | with `server_vad`, once the utterance has ended, with `audio_end_ms` and its `item_id` |
| `input_audio_buffer.committed` | at once for a commit, or with `server_vad` after `speech_stopped`, with its `item_id` and the `previous_item_id` |
| `input_audio_buffer.cleared` | for a clear |
| `conversation.item.input_audio_transcription.delta` | while the utterance goes on: text that adds to the end of what came before (below) |
| `conversation.item.input_audio_transcription.completed` | once the utterance is recognized whole, with the `transcript`, the whole text, which replaces the deltas; `usage` `{"type": "duration", "seconds": …}`, `languages` where the model names them (Qwen3-ASR), speech.cpp's own `stop` (`complete` or `model_limit`), and with `diarization` speech.cpp's own `speakers` |
| `conversation.item.input_audio_transcription.failed` | an utterance the model could not transcribe, with OpenAI's error object |
| `error` | an event the server does not take, with OpenAI's error object and the client's `event_id` |

While an utterance goes on, the server recognizes it again as audio comes, as often as the model keeps up, and the
deltas carry the beginning that two of these readings in a row agree on. They may stop short of the text, or differ from
it where a later reading changed: a client shows them while someone speaks and replaces them with the completed
`transcript`, as it does for OpenAI's `gpt-live-transcribe`. With Qwen3-ASR, each reading and the completed
`transcript` are given the reading before as their `draft`, which makes them sooner where the text stays the same.

Utterances are transcribed one after another, each in its turn among the server's other transcriptions, from when it
is committed. A session holds at most 25 MB of audio not yet transcribed, in its buffer or committed, which is 546 s;
an append past that is an `error` event (`input_audio_buffer_full`) and adds nothing.

### Session update

`session.update` sets these members of `session.audio.input`. `session.type` is `"transcription"`, and `format` is
`{"type": "audio/pcm", "rate": 24000}`.

| Member | Value |
|---|---|
| `transcription` | `model` (the recognition model's `id`), `language`, or `languages` with one tag, `prompt`, `keywords` (an array of strings as `keywords[]` takes them), and speech.cpp's own `keywords_alpha` and `keywords_guard`. Each is left as it was when left out, and taken away by `null`. `null` for the whole member stops commits from being transcribed |
| `turn_detection` | `null`, or `{"type": "server_vad"}` with `threshold`, `prefix_padding_ms` and `silence_duration_ms` ([below](#turn-detection)) |
| `noise_reduction` | `null`, or `{"type": "near_field"}` or `{"type": "far_field"}`, which need an enhancement model ([below](#noise-reduction-of-a-session)) |
| `diarization` | speech.cpp's own: `null`, or the diarization model's request options, `{}` for its defaults ([below](#speakers-of-a-session)) |

A member or value speech.cpp does not take is an `error` event rather than ignored: a conversation session
(`session.type: "realtime"`), `semantic_vad`, the members of `server_vad` that steer a response (`create_response`,
`interrupt_response`, `idle_timeout_ms`), `noise_reduction` on a server without an enhancement model, the formats
`audio/pcmu` and `audio/pcma`, rates other than 24000, `include` (log probabilities), `delay`, more than one language,
and every other client event.

### Turn detection

With `turn_detection` `server_vad`, the detection model finds where someone speaks, and each region is an utterance,
committed and transcribed as it ends. The same audio gives the same regions and texts as `chunking_strategy` with the
same values ([By regions](#by-regions)), including the 10 s limit and the effect of a short `silence_duration_ms`. A
server without a detection model answers `server_vad` with an `error` event that says to give it one:
`speech serve reazonspeech-v2 silero-vad`.

| Member | Default | Meaning |
|---|---|---|
| `threshold` | 0.5 | the speech probability from which audio counts as speech, 0 to 1 |
| `prefix_padding_ms` | 300 | the audio kept before each utterance's speech, and after it up to `silence_duration_ms` |
| `silence_duration_ms` | 500 | the silence that ends an utterance |

- `speech_started` comes once the speech has lasted long enough to be kept. The utterance is committed once
  `silence_duration_ms` of silence has followed it, within the detection's 32 ms.
- The server starts recognizing the utterance once the silence has lasted the padding it keeps after the speech, so
  the `completed` follows the commit at once where that recognition takes less than the rest of the silence (200 ms
  with the defaults). If speech starts again, the utterance goes on.
- A shorter `silence_duration_ms` gives the text sooner, and cuts sentences at shorter pauses.
- The buffer keeps only the utterance under way, or the last moments of silence, so a session can stay open through
  silence. A commit while `server_vad` runs transcribes the buffer as an utterance, the one `speech_started` named if
  speech is under way; a clear drops it. Either way, turn detection begins again on the audio that follows.

Measured on an Apple M5 with the defaults, at the median: `speech_started` comes 0.26 s after the speech begins, the first
text 0.5 to 1.5 s after it, and the `completed` 0.6 s (`qwen3-asr-0.6b`) to 0.65 s (`qwen3-asr-1.7b`) after the speech
ends.

### Connections and model changes

A connection the server refuses gets an HTTP error before the WebSocket opens:

| Refusal | Status |
|---|---|
| no recognition model | 404, or 503 while the page loads one |
| a `model` other than the recognition model held | 404 |
| a query member other than `model` | 400 |
| a web page of an origin `--cors-origin` does not allow | 403 |
| a Host other than the server's own, on a server that listens on 127.0.0.1, `::1` or `localhost` ([Access](#access)) | 403 |

While the page loads another recognition model, a commit fails with `model_loading`. Once it is loaded, a session that
named no model goes on with it, and one that named the previous model, in the address or in `session.update`, fails with
`model_not_found`. A session with `server_vad` commits the utterance under way when the page replaces the detection
model, and goes on with the new one.

### Speakers of a session

With `diarization` in `session.update`, the diarization model hears the session's audio as it arrives, in its
`low_latency` mode unless the options say otherwise. Each `completed` waits until the diarization has settled the
utterance's audio, and carries who spoke when within it:

```json
{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_…","transcript":"…",…,
 "speakers":[{"speaker":"C","start_ms":24290,"end_ms":28560},{"speaker":"B","start_ms":26970,"end_ms":28150}]}
```

- `start_ms` and `end_ms` count the session's audio as `audio_start_ms` does, cut to the utterance from its
  `speech_started` to its `speech_stopped`. Two speakers overlap where they speak at once.
- The diarization settles an utterance once it has heard about a second of the audio after it (in `low_latency`). A
  client that commits and then sends nothing gets the `completed` once more audio comes, silence included, or once it
  sets `diarization` to `null`. The utterances after it are transcribed meanwhile, and their `completed` follow in order.
- Speakers are labeled `A`, `B` and on in the order they first speak in the session, as `diarized_json` labels them,
  and each session labels its own.
- The options are those of the diarization model, such as `{"streaming_mode": "very_low_latency"}`, applied after the
  server's `--diarize.` defaults. One it does not take, or a value out of its range, is an `error` event with the member
  at fault in `param`.
- A `session.update` with the same options keeps the diarization and its labels. Other options, or `diarization` given
  again after `null`, start a new diarization of the audio that follows, whose speakers take labels after those used
  before. `null` ends it; an utterance committed before then still carries the speakers found.
- A server without a diarization model answers `diarization` with an `error` event that says to give it one.

Measured on an Apple M5 with `qwen3-asr-1.7b` (Q8_0) and `nemotron-3-diarization` in F16: the `completed` of an
utterance came 1.2 s after its speech ended (p50, 1.3 to 1.5 s at p90), 0.3 s later than without diarization, and the
server held 0.2 GB more.

### Noise reduction of a session

With an enhancement model held, `noise_reduction` `{"type": "near_field"}` or `{"type": "far_field"}` enhances each
utterance whole once it is committed, or once `server_vad` finds its end, before its completed `transcript`. Both types
run the same model. Unlike OpenAI's, the turn detection and the deltas hear the audio as it arrives, not enhanced. The
enhancement adds its time to each completion. `null`, the default, turns it off. [cli.md](cli.md#enhancing-before-the-recognition)
says when enhancement helps.

```python
connection.session.update(session={"type": "transcription", "audio": {"input": {
    "noise_reduction": {"type": "far_field"}, "turn_detection": {"type": "server_vad"}}}})
```

## Conversations

`/v1/dialogue` is a WebSocket of speech.cpp's own on which a client talks with the dialogue model. The client sends the
audio it hears as it comes, and the model answers each frame of it (133 ms for `haru-4b`) with a frame of its own audio
and the text it began to say in it, also while the client speaks. OpenAI's clients do not speak it.

| Client sends | Meaning |
|---|---|
| `{"type":"start", ...}` | the first message: `sample_rate`, the rate of the audio it will send, the model's (24000 for `haru-4b`) unless given, and the model's request options by name, such as `voice`, `language`, `seed`, `speak_first` or Haru's character card (`name`, `persona`, ...), which `speech info` lists |
| binary messages | the audio heard, 16-bit little-endian mono PCM at `sample_rate`, in pieces of any length |
| `{"type":"hang_up"}` | ends the conversation; the audio short of a frame is dropped |

| Server sends | Meaning |
|---|---|
| `{"type":"started","sample_rate":24000,"frame_samples":3200}` | the prompt has run; the model's rate and frame |
| binary messages | each frame of the model's audio, 16-bit little-endian mono PCM at the model's rate: the first answers the prompt, and each later one a frame heard |
| `{"type":"text","text":"..."}` | the text the model began to say in the frame that comes next |
| `{"type":"end","frames":31,"samples":99200}` | the answer to `hang_up`, after the last frame; then the server closes |
| `{"type":"error","error":{...}}` | a failure, as in [Errors](#errors), such as an option out of range or `max_seconds` reached; then the server closes |

- The server computes each frame once its audio has arrived, and keeps no time. A client that plays the frames as they
  come sees whether they keep up; the page stops a conversation that has fallen a second behind.
- One conversation runs at a time. Another is refused with a 409 (`conversation_in_progress`) until it ends, and a
  client that goes away ends its own.
- A conversation holds the memory of its `max_seconds` from its start (about 1.7 GB for the 60 minutes of `haru-4b`),
  which a lower `max_seconds` in the start message or as a flag (`--max-seconds 600`) reduces.

## Enhancements

`POST /v1/audio/enhancements` is speech.cpp's own endpoint. Its request is a `multipart/form-data` form as a
transcription's is, and its answer is audio as a speech's is.

| Member | Meaning |
|---|---|
| `file` | the audio, required: a WAV file, 16-, 24- or 32-bit PCM or 32-bit float, its channels averaged, at a rate the model takes (8000 to 48000 Hz for `re-use`) unless `bwe` resamples it |
| `model` | the enhancement model's `id`, or left out |
| `response_format` | `wav` (the default) or `pcm` |
| any other field | an option of the vocabulary by its name, such as `chunk_size_in_seconds`, `hop_length_portion` or `bwe`, its value written as on the command line, which the model checks |

| Response | What it sends |
|---|---|
| `wav` | the whole file, 16-bit mono at the rate it was enhanced at, the file's own or `bwe`'s, once the audio is enhanced, with `X-Sample-Rate` and `X-Speech-Stop` |
| `pcm` | raw 16-bit little-endian mono at that rate, `Content-Type: audio/pcm`, streamed as each part of it is settled, a chunk and a hop after its audio, with `X-Sample-Rate` |

```sh
curl http://127.0.0.1:8080/v1/audio/enhancements -F file=@street.wav -o clean.wav
curl http://127.0.0.1:8080/v1/audio/enhancements -F file=@call-8k.wav -F bwe=16000 -o wide.wav
```

A file at a rate the model does not take, or shorter than its STFT (20 ms), is refused with a 400 (`param` `file`).

## Errors

Errors have OpenAI's shape, `{"error":{"message":...,"type":...,"param":...,"code":...}}`, and `param` is the input at
fault:

| Category | HTTP | `type` | `code` |
|---|---|---|---|
| `invalid_argument` | 400 | `invalid_request_error` | `invalid_value` |
| `unsupported` | 400 | `invalid_request_error` | `unsupported_parameter` |
| `out_of_range` | 400 | `invalid_request_error` | `unsupported_value` |
| `model_file`, `device`, `out_of_memory`, `io`, `internal` | 500 | `server_error` | the category's name |

- An unknown voice is a 400 `unsupported_value` with `param` `voice`, and a `speed` on Qwen3-TTS a 400
  `unsupported_parameter`. A member the server does not have is a 400 `unknown_parameter`.
- A refused request gets its error status before any audio. An error while a stream runs ends a `pcm` stream early,
  which the client reads as a broken transfer, and an SSE stream with `{"type":"error","error":{...}}`.

## The page

`speech serve --open` opens a page on which to try models without writing a request. The server prints its address,
`http://127.0.0.1:8080/`. It is built into `speech` and needs nothing from the network; [Access](#access) says where it
is served and who may use it.

- Four tabs: Speak, Transcribe, Live and Talk. At the top of each, a picker lists the catalog's models of its task, in
  every type, with their sizes, whether they are fetched and their languages. Picking one fetches it, with progress
  that can be cancelled and resumes the next time, and loads it in place of the model of its task. The page loads only
  models of the catalog and removes none; `speech rm` does.
- The options' fields start at the defaults the command line gave a model, and a field left as it is keeps them.
- Speak takes a text and the model's options, plays the speech as the server streams it, and can play it again, save it
  as a WAVE file or hand it to Transcribe. For Irodori-TTS it makes a voice from a recording dropped on it or recorded in
  the browser.
- Transcribe takes an audio file in any format the browser decodes, or a recording, and shows the text, the language
  heard, the time it took and the segments. A second picker holds a detection model: with one, the audio is transcribed
  by regions (`chunking_strategy`); without one, audio up to a minute is transcribed whole, and longer audio asks for
  one. A file larger than the server takes in one request is sent in pieces of about 12 minutes cut at a pause, whose
  texts are joined.
- Live transcribes the microphone while you speak, over `/v1/realtime` with `server_vad`, so it needs a detection model,
  which a second picker holds; Transcribe and Live share the recognition and detection models. The text of an utterance
  under way is shown in grey and grows as the readings agree; once a pause ends the utterance, its final text replaces
  it. More options set that pause, 500 ms unless changed.
- Talk holds a conversation with the dialogue model through the microphone and the speakers. Use headphones, since the
  model hears what the speakers play. Before it starts, the panel shows the model's options, Haru's character card
  among them, and makes a voice from a recording of a speaker whose voice you have the right to use. While it runs, two
  lanes show the conversation, you above and the model below, with the model's text below them.
