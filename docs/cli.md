# Command line

This page lists the subcommands of `speech` and their options. `speech <subcommand> --help` prints the same in short.

| Subcommand | What it does |
|---|---|
| [`speech tts`](#speech-tts) | speaks text into a WAVE file or to stdout |
| [`speech asr`](#speech-asr) | writes the text of WAVE files, or of the microphone as someone speaks |
| [`speech vad`](#speech-vad) | writes where someone speaks in WAVE files |
| [`speech diarize`](#speech-diarize) | writes who speaks where in WAVE files |
| [`speech enhance`](#speech-enhance) | removes noise and other degradations from WAVE files, or from audio on stdin |
| [`speech talk`](#speech-talk) | holds a conversation with a model that listens and speaks at once, through the microphone or on a WAVE file |
| [`speech voice`](#speech-voice) | makes a voice file for Irodori-TTS or Drama 3 from reference recordings |
| [`speech info`](#speech-info) | prints what a model file says of its model, without loading it |
| [`speech devices`](#speech-devices) | lists the devices a model can run on |
| [`speech models`](#speech-models) | lists the models of the catalog, what is fetched, and which model to start with |
| [`speech pull`](#speech-pull) | fetches models before their use |
| [`speech rm`](#speech-rm) | removes fetched models, or the old files no model names |
| [`speech quantize`](#speech-quantize) | writes a model file of F32 weights in another weight type |
| [`speech update`](#speech-update) | installs the latest release, or says whether one is out |
| [`speech serve`](server.md) | serves a model of each task over HTTP with OpenAI's audio API, and a page to try models on |
| [`speech worker`](worker.md) | serves a model over JSON Lines on stdin and stdout, for programs such as ASIST |

## Examples

```sh
# One sentence to a file, with a Qwen3-TTS speaker
speech tts qwen3-tts-0.6b --voice ono_anna --seed 42 -o out.wav "明日の東京は晴れです。"

# A voice file from a reference recording, then a text file, one sentence per line, into one WAVE file in that voice
speech voice irodori-tts-mf me.wav me.voice.gguf
speech tts irodori-tts-mf --add-voice me=me.voice.gguf --voice me -o story.wav < story.txt

# Straight into a player, which starts as the first audio arrives
echo "こんにちは。" | speech tts irodori-tts-mf --add-voice me=me.voice.gguf --voice me -o - | ffplay -nodisp -autoexit -

# The text of recordings, and their segments with their times as JSON Lines
speech asr reazonspeech-v2 meeting.wav
speech asr parakeet-tdt_ctc-0.6b-ja --timestamps --format json one.wav two.wav > texts.jsonl

# The text of a recording in Japanese, told the names it holds
speech asr qwen3-asr-1.7b --language ja --prompt "Claude Code、渋谷" meeting.wav
speech asr haas-ja-v1.0 --keywords $'Haas=ハース\nThird Intelligence=サードインテリジェンス' talk.wav

# The text of a long recording, recognized region by region where someone speaks
speech asr reazonspeech-v2 --vad silero-vad meeting.wav

# The microphone, each utterance's text as it is said, until Ctrl-C
speech asr reazonspeech-v2 --vad silero-vad --live

# Each region of a meeting with the speakers who speak in it
speech asr qwen3-asr-1.7b --vad silero-vad --diarize nemotron-3-diarization meeting.wav

# Where someone speaks in a recording, in regions of 10 s at most, and each region as a WAVE file of its own
speech vad silero-vad --max-speech-duration-s 10 meeting.wav
speech vad silero-vad --split regions/ meeting.wav       # regions/meeting-1.wav, regions/meeting-2.wav, ...

# Who speaks where in a recording, as RTTM
speech diarize nemotron-3-diarization --format rttm meeting.wav > meeting.rttm

# A noisy recording cleaned, and the text of a recording made in a crowd, cleaned before it is recognized
speech enhance re-use -o clean.wav street.wav
speech asr qwen3-asr-1.7b --enhance re-use street.wav

# A conversation through the microphone and headphones, until Ctrl-C, with a character the model plays
speech talk haru-4b --live --language ja --name ハル --persona "落ち着いた話し方をする大学生。"

# What a model file holds, without loading it
speech info irodori-tts-mf
```

## Rules for every subcommand

- **MODEL** is a model file, whose path ends in `.gguf`, or `NAME[:TYPE]` of a model in `speech models`, which is
  fetched the first time it is used ([models.md](models.md)).
- **`--device NAME`** is `auto` (the default: the first GPU, or the CPU on a machine without one), `gpu`, `cpu`, or a
  name that `speech devices` lists. **`--threads N`** is the CPU's threads; by default the machine's performance cores.
- **Request options.** `speech tts`, `asr`, `vad`, `diarize`, `enhance` and `talk` take every option of the C API's
  vocabulary as a flag of its name in kebab-case: `duration_scale` is `--duration-scale` ([c-api.md](c-api.md#options)).
  `speech info MODEL` lists the options a model takes, with their defaults and ranges. The model refuses an option it
  does not take: Qwen3-TTS answers `--speed 1.5` with `speech: unsupported (speed): ...`. A required option, such as
  `--voice` for Qwen3-TTS, is checked before the model loads, and the failure lists the voices to choose from.
- A value follows its flag or an `=`: `--seed 7` or `--seed=7`. A number is read whole: `--steps 4x` is a usage error.
- A boolean flag alone means true, and takes `true` or `false` only after an `=`: `--timestamps`, `--do-sample=false`.
- An argument that begins with `-`, such as a text, follows `--`.
- A misspelled flag, subcommand or model name is answered with the likely one:
  `speech tts has no flag --vioce; did you mean --voice?`.
- stdout carries the output alone, and every log goes to stderr. On a terminal, a step that takes time, such as loading
  a model, shows as a line with a spinner and its seconds. `NO_COLOR=1` turns colors off. In a pipe or a file the same
  lines come without color or spinner.
- Speed is given as RTFx: the seconds of audio over the seconds they took, so larger is faster.
- On Windows the command line is read as UTF-8, and stdin and stdout are binary.
- `speech --version` prints the release and the C API's version: `speech.cpp 0.15.0, C API 4.6`.
- On a terminal, a subcommand says on stderr when a later release is out, once it ends (`speech serve` as it starts):
  `speech: speech.cpp 0.15.1 is out (this is 0.15.0); run speech update to install it`. It asks github.com at most once a
  day, and only when stderr is a terminal, so scripts and programs that start `speech` never make the request. The
  worker never asks. `SPEECH_NO_UPDATE_CHECK=1` turns it off.

| Exit | Meaning |
|---|---|
| 0 | done |
| 1 | a failure, printed on stderr as `speech: <code> (<option>): <message>`. The code is the library's error category ([c-api.md](c-api.md#errors)) and the option is the input at fault; the parentheses are left out when there is none |
| 2 | a command line that cannot run, printed with a pointer to `speech <subcommand> --help` |
| 3 | a request stopped at the most the model makes (`model_limit`): for `speech tts` the longest speech, and the WAVE file is complete; for `speech asr` the most tokens of a text or a loop of them, and every file's text is written |

## speech tts

```
speech tts MODEL -o FILE|- [options] [TEXT]
  --add-voice NAME=FILE    add a voice from a voice file or a WAVE file before speaking; repeatable
  --original-audio FILE    a WAVE file of the speech each text continues, whose text --original-text gives
  --device NAME --threads N
  -v                       also report the model, and each request's seed and stop reason
  --voice NAME --language TAG --seed N ... every request option
```

- Speaks TEXT, or without it each non-empty line of stdin (UTF-8) as a text of its own, into one 16-bit mono WAVE at
  the model's rate. `-o -` writes it to stdout.
- `--voice` is required. Qwen3-TTS has named speakers; Irodori-TTS and Drama 3 take voices added with `--add-voice`
  ([models.md](models.md#voices)).
- Irodori-TTS v4 speaks at most 30 s in one request, so a text of several sentences is spoken one sentence at a time,
  with a pause of 0.9 s between them. A sentence too long for one request is cut at its commas, or at its spaces; a run
  of text with neither that is still too long fails. `irodori-tts-v5` speaks a text whole, its first sentence alone and
  the rest continuing it. Qwen3-TTS speaks a text whole, up to 24565 tokens.
- `--original-audio` and `--original-text` give the speech a text continues and its words, for a model that takes
  `original_text` (`irodori-tts-v5`), so that the text keeps that speech's voice and way of speaking.
- `--seed` applies to every text and every sentence. Without it, each text draws its own seed, which `-v` reports. The
  same seed gives the same audio on the same device.
- A request that stops at `--max-seconds`, or at the longest speech the model makes (655 s for Qwen3-TTS), is reported
  on stderr whatever `-v` says.
- The WAVE is written as the audio is made, so a player that reads stdout starts on the first audio. A run that fails
  removes the WAVE file it was writing.
- stderr reports the load time and, for each text, its seconds of audio, how many requests it took when more than one,
  its time to first audio, the time to its end, and its RTFx.

## speech asr

```
speech asr MODEL [options] AUDIO.wav...|-|--live
  --format text|json       text (the default) or one JSON object per file, or per event, and line
  --vad MODEL              transcribe by the regions where this detection model finds speech
  --live                   transcribe the default microphone until Ctrl-C, with --vad
  --diarize MODEL          give each region the speakers this diarization model finds, with --vad
  --enhance MODEL          remove noise with this enhancement model before the recognition
  --rate HZ                the rate of the PCM that - reads from stdin, 16000 unless given
  --device NAME --threads N
  -v                       also report the release, the sample rate and the model's languages, and each utterance
  --language TAG --timestamps --prompt TEXT --decoding beam|greedy ... every request option
```

- Recognizes each WAVE file in the order given: 16-, 24- or 32-bit PCM or 32-bit float at any rate, with its channels
  averaged and resampled to the model's rate. Convert other formats first: `ffmpeg -i in.mp3 out.wav`.
- `text` writes one line per file. With `--timestamps` it writes one line per segment instead,
  `FILE<TAB>START<TAB>END<TAB>TEXT`, with the times in seconds and three decimals. With `--speakers`, for a model that
  tells who speaks (Nemotron 3.5 Transcribe), the line is `FILE<TAB>START<TAB>END<TAB>SPEAKER<TAB>TEXT`, where `SPEAKER`
  is the model's number from 0, or `-` for words before it named one. Where the model cannot time its text, the line
  has empty times and the whole text, and stderr says why.
- `json` writes `{"file":…,"text":…,"stop":…}` for each file, in the form of the worker's `end`
  ([worker.md](worker.md#answers)). It adds `"languages"` where the model names the languages it heard (Qwen3-ASR),
  `"segments"` and `"tokens"` with `--timestamps`, `"segments"` with their `"speaker"` with `--speakers`, and `"untimed"`
  where the model cannot time its text.
- `--speakers` is refused with `--vad`, whose regions would each number their speakers.
- stderr reports the load time and, for each file, its seconds of audio, the time to its text and the RTFx. It also
  reports a recognition that stopped at the most tokens the model writes (4096 for Qwen3-ASR) or in a loop that
  Nemotron 3.5 Transcribe's guardrail keeps once; the command then exits with 3 once every file's text is written.
- A failure names the file. The lines of the files before it are already on stdout.

### Transcribing by regions

`--vad MODEL` names a detection model ([models/silero-vad.md](models/silero-vad.md)), which runs on the CPU with one
thread whatever `--device` and `--threads` say. It finds where someone speaks in each file, and each region is
recognized alone. Given a long stretch with several sentences, a recognizer can drop whole sentences and write words
where no one speaks; by regions it hears one or a few sentences at a time.

- The texts are joined in order, with a space between two regions unless either side is Japanese or Chinese text or
  already has one.
- Segments and tokens have the times of the whole file, and `languages` lists the languages heard in order.
- A file in which no one speaks gives an empty text.

The detection takes the flags of `speech vad`, with these defaults, which are those of OpenAI's `server_vad` and a
longest region:

| Flag | Default | Meaning |
|---|---|---|
| `--threshold X` | 0.5 | the speech probability from which audio counts as speech |
| `--speech-pad-ms N` | 300 | the audio kept before each region's speech, and after it up to `--min-silence-duration-ms` |
| `--min-silence-duration-ms N` | 500 | the silence that ends a region |
| `--max-speech-duration-s S` | 10 | the longest region; a longer one is cut at its longest silence |
| `--min-speech-duration-ms N` | 250 | the shortest region kept |

The padding after a region's speech is never longer than the silence that ends it, so a region ends as soon as that
silence has passed, as `server_vad` ends a turn. `speech vad` pads its regions as Silero VAD does, so its regions can
differ from those of `speech asr --vad` where two lie close together or the silence is shorter than the padding.

### Speakers

With `--vad`, `--diarize MODEL` names a diarization model ([models/nemotron-diarization.md](models/nemotron-diarization.md)), which runs on
the device of the recognition model. It finds who speaks when in each whole file, in its `offline` mode as
`speech diarize` does, and each region carries the speakers within it:

- `text` writes a line per region, `FILE<TAB>START<TAB>END<TAB>SPEAKER<TAB>TEXT`, with the region's times in seconds,
  and as `SPEAKER` the number of the one who speaks the most in it, or `-` where no one does.
- `json` adds `"regions"` to each file's object, each `{"start", "end", "text", "speakers": [{"speaker", "start", "end"}]}`,
  with every speaker's parts of the region in seconds of the file.

Speakers are numbered from 0 in the order they first speak in the file. The diarization model takes the flags of
`speech diarize` that the other models do not take, such as `--streaming-mode` and `--onset`.

### Enhancing before the recognition

`--enhance MODEL` names an enhancement model ([models/re-use.md](models/re-use.md)), which runs on the device of the
recognition model and takes the flags of `speech enhance` that no other model takes, such as `--chunk-size-in-seconds`.
Each file is enhanced whole, and with `--vad` its regions are found in the enhanced audio.

Enhancement is off unless `--enhance` is given. It can help a fast recognizer on audio recorded in a crowd or on a
street, does little for `qwen3-asr-1.7b`, and hurts both on audio that holds music or other voices, such as
television. Compare both on your own audio.

### Transcribing as someone speaks

With `--vad`, `--live` transcribes the default microphone until Ctrl-C, and `-` reads 16-bit little-endian mono PCM from
stdin at `--rate`, 8000 Hz or more, until it ends. Each region is written as it ends, and the same audio gives the same
regions and texts as a file.

```sh
speech asr reazonspeech-v2 --vad silero-vad --live
speech asr qwen3-asr-0.6b --vad silero-vad --live --format json > events.jsonl
```

- `text` writes each utterance's text as a line. On a terminal, the line shows the text as it is said and is replaced
  by the final text once the utterance ends.
- `json` writes OpenAI's Realtime server events, one per line, as `/v1/realtime` sends them, from
  `input_audio_buffer.speech_started` to `conversation.item.input_audio_transcription.completed`
  ([server.md](server.md#realtime-transcription)). How soon each comes is given in
  [server.md](server.md#turn-detection).
- With `--diarize`, the diarization hears the audio as it arrives, in its `low_latency` mode unless `--streaming-mode`
  says otherwise, and each utterance waits until the diarization has settled its audio. In `text` its line begins with
  the number of its main speaker and a tab; in `json` its `completed` carries `"speakers"`, as on `/v1/realtime`
  ([server.md](server.md#speakers-of-a-session)).
- With `--enhance`, each utterance is enhanced whole once it has ended, which adds the enhancement's time to its final
  text. The detection and the text shown while someone speaks hear the audio as it arrives.
- `--timestamps` is refused: the times of an utterance are in its events.
- stderr reports the microphone and its rate, and at the end the utterances and the time the detection took; `-v` also
  reports each utterance as it ends. A recognition that fails ends the run with exit 1, after the `failed` event in
  JSON.
- Utterances wait for their recognition while the recognizer is behind, up to 13.1 million samples (13.6 min at
  16 kHz). Past that, `-` reads stdin no faster than the recognition goes, and `--live` ends with `out_of_memory`.
  Options that keep that much audio before an utterance is committed, such as a `--speech-pad-ms` of minutes, also end
  with `out_of_memory`.

On macOS, a program reaches the microphone through the app it runs in, such as Terminal or iTerm2. The first time,
macOS asks whether that app may use the microphone; afterwards the setting is in System Settings, Privacy & Security,
Microphone. Without it the program hears only silence, and `speech` says so on stderr after 3 s. The same holds for
`speech talk --live`.

## speech vad

```
speech vad MODEL [options] AUDIO.wav...
  --format text|json       text (the default) or one JSON object per file and line
  --split DIR              also write each region as a WAVE file in DIR
  --device NAME --threads N
  -v                       also report the release and the sample rate
  --threshold X --min-speech-duration-ms N --min-silence-duration-ms N --speech-pad-ms N
  --max-speech-duration-s S ... every request option
```

- Finds where someone speaks in each WAVE file in the order given, with a detection model
  ([models/silero-vad.md](models/silero-vad.md)). It reads the files as `speech asr` does.
- `text` writes one line per region, `FILE<TAB>START<TAB>END`, with the times in seconds and three decimals. A file
  without speech writes no line.
- `json` writes `{"file":…,"regions":[{"start":…,"end":…}]}` for each file.
- `--split DIR` also writes each region as a 16-bit mono WAVE file at the file's rate into DIR, which it makes if
  needed: `meeting-1.wav`, `meeting-2.wav` and so on, zero-padded to the digits of the last number so that they sort in
  order (`meeting-01.wav` where there are ten or more). Files of one name in different folders are refused, since their
  regions would take the same names, and so is a region file that would overwrite a file given.
- stderr reports the load time and, for each file, its seconds of audio, the time to its regions, the RTFx and the
  number of regions.

## speech diarize

```
speech diarize MODEL [options] AUDIO.wav...
  --format text|json|rttm  text (the default), one JSON object per file and line, or RTTM
  --device NAME --threads N
  -v                       also report the release and the sample rate
  --streaming-mode NAME --chunk-len N --onset X --min-duration-off S ... every request option
```

- Finds who speaks where in each WAVE file in the order given, with a diarization model
  ([models/nemotron-diarization.md](models/nemotron-diarization.md)), in chunks of `--streaming-mode`, `offline` unless given. It reads the
  files as `speech asr` does.
- `text` writes one line per segment, `FILE<TAB>START<TAB>END<TAB>SPEAKER`, in order of their starts, with the times in
  seconds and three decimals and the speakers numbered from 0 in the order they first speak in the file. A file
  without speech writes no line.
- `json` writes `{"file":…,"segments":[{"start":…,"end":…,"speaker":…}]}` for each file.
- `rttm` writes `SPEAKER <id> 1 <start> <duration> <NA> <NA> speaker_<n> <NA> <NA>` for each segment, which DER scorers
  read. The id is the file's name without its folder and extension; a file whose name holds a space is refused.
- stderr reports the load time and, for each file, its seconds of audio, the time to its segments, the RTFx, and the
  number of segments and speakers.

## speech enhance

```
speech enhance MODEL -o FILE|DIR|- [options] AUDIO.wav...|-
  -o FILE|DIR              the WAVE file to write, a folder for several, or - for stdout
  --rate HZ                the rate of the PCM that - reads from stdin, 16000 unless given
  --device NAME --threads N
  -v                       also report the release
  --chunk-size-in-seconds S --hop-length-portion P --bwe HZ ... every request option
```

- Enhances each WAVE file with an enhancement model ([models/re-use.md](models/re-use.md)), removing noise,
  reverberation and other degradations, and writes it as a 16-bit mono WAVE at the rate it was enhanced at: the file's
  own, or `--bwe`'s. It reads the files as `speech asr` does.
- One file goes to the file `-o` names, or to stdout with `-o -`. Several go to the folder `-o` names, made if needed,
  each under its own name with `.wav`. Two inputs of one name, and an output that is one of the inputs, are refused
  before anything is written. A run that fails removes the file it was writing.
- The WAVE is written as the audio comes. The model takes the audio in chunks of `--chunk-size-in-seconds` (5 s for
  `re-use`) that start every `--hop-length-portion` of a chunk (0.5), and each part of the audio is final once the chunk
  after it is done. A chunk at least as long as a file enhances it whole.
- `-` reads 16-bit little-endian mono PCM at `--rate` from stdin until it ends, and writes each part of the WAVE as it
  settles, a chunk and a hop after its audio arrives. The samples are the same as for the same audio in a file.
- `--bwe HZ` resamples the audio to that rate before it is enhanced, within the model's rates (8000 to 48000 Hz for
  `re-use`). A rate above the file's lets the model fill in the band the file lacks.
- stderr reports the load time and, for each file, its seconds of audio, the time they took and the RTFx.

## speech talk

```
speech talk MODEL [options] --live|-o FILE|- AUDIO.wav
  --live                   talk through the default microphone and audio output until Ctrl-C
  -o FILE                  the WAVE file to write the model's reply to, or - for stdout
  --add-voice NAME=FILE    add a voice from a voice file or a WAVE file before the conversation
  --device NAME --threads N --no-warmup
  -v                       also report the release
  --voice NAME --language L --persona TEXT --max-seconds S ... every request option
```

- Holds a conversation with a dialogue model ([models/haru.md](models/haru.md)), which hears a frame of audio and gives
  a frame of its own, with the text it says in it, one frame ahead: 3,200 samples at 24 kHz, 133 ms, for `haru-4b`.
- `--live` hears the default microphone and plays the model's frames on the default audio output as they come, until
  Ctrl-C, and writes the model's text on stdout as it says it. Use headphones: nothing removes the echo, so with
  speakers the model hears itself. A GPU is warmed up before the conversation unless `--no-warmup` is given.
- A live conversation that falls 1 s behind stops with `speech: device: the conversation has fallen ... behind`. The
  device computes the model's frames slower than they last; a smaller type of the model or a faster device keeps up.
  No audio is dropped.
- With `AUDIO.wav` it hears the file, read as `speech asr` reads it, and writes the model's frames end to end as a
  16-bit mono WAVE at the model's rate to `-o`, or to stdout with `-o -`: one frame for the start and one for each whole
  frame of the file, so the reply lines up with the file in time. The text goes to stdout, or to stderr with `-o -`. The
  frames are those a live conversation gives for the same audio. `--no-warmup` is refused here, and so is an output
  that is the file heard. A run that fails removes the file it was writing.
- A conversation lasts `--max-seconds` at most, the model's own unless given (3600 s for `haru-4b`), and holds the
  memory of that length from its start. One that reaches it stops with `speech: out_of_range (max_seconds)`, and one
  whose memory does not fit on the device stops at its start with `speech: out_of_memory (max_seconds)`.
- stderr reports the load time and the seconds of audio the model gave, the time it took to compute them and the RTFx.

## speech voice

```
speech voice MODEL ((REFERENCE.wav | VOICE.gguf)... | EMBEDDING.speaker.safetensors) OUT.gguf [options]
  --lufs LUFS              Irodori-TTS: bring each recording to this loudness instead of the model's (-16)
  --keep-loudness          Irodori-TTS: keep each recording's loudness, scaling down a peak above 1
  --transcript TEXT        Drama 3: the words of a recording, one for each recording in their order
  --speaker N              Drama 3: the speaker of a recording or voice file, one for each in their order
  --device NAME            cpu (the default here), auto, gpu or a name speech devices lists
  --threads N -v
```

- Makes a voice file for a model that takes voice files (Irodori-TTS, Drama 3) from one or more recordings at any rate.
  Each is encoded on its own and the results are joined in order. Only the codec is read from MODEL.
- The device is `cpu` by default, which encodes a voice closest to the official encoder.
- Drama 3 needs the words each recording speaks, one `--transcript` per recording. A recording is speaker 0 unless
  `--speaker` gives another, and a Drama 3 voice file given as an input keeps its speakers unless `--speaker` gives
  one. So a voice for a scene is put together from voices made before, without encoding them again:

  ```sh
  speech voice drama-3 woman.wav --transcript "今日はいい天気ですね。" woman.voice.gguf
  speech voice drama-3 man.wav --transcript "明日は雨の予報です。" man.voice.gguf
  speech voice drama-3 woman.voice.gguf man.voice.gguf --speaker 0 --speaker 1 cast.voice.gguf
  speech tts drama-3 --add-voice cast=cast.voice.gguf --voice cast -o scene.wav \
    "<|speaker:0|> 晴れたね。<|speaker:1|> 明日は雨だって。"
  ```

- A `.speaker.safetensors` file, a speaker-inversion embedding as Irodori-TTS's runtime saves one, makes a voice for
  MODEL alone. It is the whole voice: a second embedding or a recording beside it is refused.
- [models/irodori-tts.md](models/irodori-tts.md#voices) and [models/drama3.md](models/drama3.md#voices) say what a
  voice file holds.

## speech info

```
speech info MODEL [--json] [--meta]
```

- Prints the model's information without loading it: its name, organization, model line, size label, finetune, version,
  license, source and weight type; its architecture and layout; its task and rate; its languages and voices; each option
  with its type, default, range or choices and whether it steers; the longest text; and the sizes.
- `--json` prints it as JSON instead ([c-api.md](c-api.md#model-information-as-json)), the object the worker's `ready`
  and the server's `/v1/models` carry.
- `--meta` adds every metadata entry of the GGUF file: as `key = value` in text, with an array of more than eight items
  shortened and its length given, and whole as a `meta` object in JSON.

## speech devices

```
speech devices [--json]
```

Lists the CPU and the GPUs, with their kind (`cpu`, `gpu` or `igpu`), description and memory. `--json` prints one
object, for a program that chooses a device before it starts a worker:

```json
{"devices":[{"name":"Vulkan0","description":"NVIDIA GeForce RTX 2080","kind":"gpu","memory_total":8589934592,"memory_free":7516192768}]}
```

## speech models

```
speech models [--json]
```

Lists the catalog: each file of each model with its type, size, whether it is fetched (`yes`, `no`, or how much of a
stopped fetch is there), its task and its languages; then the model to start with for each language, and the old files
in the model folder. A model's name alone fetches its default type, and `NAME:TYPE` another. The listing below is what
a pipe or a file gets. On a terminal the list groups the models by task, marks a fetched file with a check, and gives a
model's languages once, cut to the terminal's width.

```
NAME                           TYPE    SIZE     FETCHED  TASK         LANGUAGES
qwen3-tts-0.6b                 q8_0    1.21 GB  no       synthesis    de en es fr it ja ko pt ru zh
qwen3-tts-0.6b:q6_k            q6_k    0.99 GB  no       synthesis    de en es fr it ja ko pt ru zh
qwen3-tts-0.6b:q5_k            q5_k    0.87 GB  no       synthesis    de en es fr it ja ko pt ru zh
qwen3-tts-0.6b:q4_k            q4_k    0.76 GB  no       synthesis    de en es fr it ja ko pt ru zh
...
reazonspeech-v2                q8_0    0.66 GB  no       recognition  ja
reazonspeech-v2:f16            f16     1.24 GB  no       recognition  ja
...

The model to start with for each language:
  synthesis    qwen3-tts-0.6b                 de en es fr it ja ko pt ru zh
  recognition  qwen3-asr-0.6b                 ar cs da de el en es fa fi fil fr hi hu id it ko mk ms nl pl pt ro ru sv th tr vi yue zh
               reazonspeech-v2                ja
               parakeet-tdt-0.6b-v3           bg et hr lt lv mt sk sl uk

A subcommand given a NAME[:TYPE] fetches its file the first time; speech pull fetches it ahead, and speech rm removes it.

Old files, which no model of this release names; speech rm --old removes them:
  1.89 GB  sakasegawa--Irodori-TTS-v4.1-Small-MF-GGUF/99e5d77f6d92a70d4b9bff52829ac118fa1bf7d3/Irodori-TTS-848M-MF-v4.1-F16.gguf
```

`--json` prints one object for programs: `version`, `directory`, `models` and `old`. Each model has `name`,
`repository`, `revision`, `task`, `languages`, `voice_files`, `start` (the languages it is the model to start with for),
`type` (the type its name alone means) and `files`. Each file has `type`, `file`, `size`, `sha256`, `url`, `path` in the
model folder, `fetched`, and `partial`, the bytes of a stopped fetch. Each old file has `path` and `size`.

## speech pull

```
speech pull NAME[:TYPE]...
```

Fetches each model's file unless it is in the model folder, and prints its path on stdout, so that
`model=$(speech pull qwen3-asr-0.6b)` gives a script the path. A stopped fetch resumes. On stderr it says what it
fetches and from where, its progress and rate, and that it checked the SHA-256. On a terminal the progress is one line
with a bar, rewritten as it moves.

```
fetching qwen3-asr-0.6b, Qwen3-ASR-0.6B-Q8_0.gguf (0.84 GB), from https://huggingface.co/sakasegawa/Qwen3-ASR-0.6B-GGUF into ...
resuming at 7 MB of 842 MB
  87 MB of 842 MB, 10%, 5.2 MB/s
  ...
fetched qwen3-asr-0.6b in 134 s and checked its SHA-256
```

## speech rm

```
speech rm NAME[:TYPE]... | speech rm --old
```

Removes each model's file, with what was fetched of it and the folders this leaves empty. `--old` removes every file
that no model of this release names. `speech rm` waits for a process that is fetching the same file. A model that is
not in the folder is refused with exit 1, before anything is removed.

## speech quantize

```
speech quantize MODEL OUT --type f16|q8_0|q6_k|q5_k|q4_k|iq4_nl
```

- Writes MODEL, a model file of F32 weights, in another weight type, on the CPU. Some tensors stay in a wider type, as
  each family needs. A file in another type than F32 is refused.
- Nemotron 3.5 Transcribe takes `f16`, `q8_0` and `iq4_nl`, and every other model every type but `iq4_nl`. The files of
  Silero VAD and RE-USE (`silero-vad`, `re-use`, `re-use-laughter`) are F32 alone and are refused.
- OUT is the file to write, or a folder, in which the file takes its usual name, such as `Qwen3-ASR-0.6B-Q4_K.gguf`.
- `q6_k`, `q5_k` and `q4_k` make smaller files that compute less exactly. Each model's page gives the accuracy of its
  types under Weight types ([models.md](models.md)).
- The F32 file comes from the official checkpoint through the model's converter, in a clone of this repository with
  [uv](https://docs.astral.sh/uv/):

  ```sh
  cd reference/qwen3-asr && uv run python convert.py Qwen3-ASR-0.6B ../../models   # models/Qwen3-ASR-0.6B-F32.gguf
  speech quantize ../../models/Qwen3-ASR-0.6B-F32.gguf ../../models --type q4_k
  ```

  The other converters are `reference/qwen3-tts/convert.py 0.6b|1.7b`, `reference/irodori-tts/convert.py mf|rf`,
  `reference/fastconformer/convert.py <model name>` and `reference/nemotron-transcribe/convert.py`.

## speech update

```
speech update [--check]
```

Asks github.com for the latest release. When it is later than this one, and this `speech` is the one the installer put
in place, `speech update` runs the installer with `--no-modify-path` (`-NoModifyPath` on Windows), which downloads the
release, checks it against the release's `SHA256SUMS` and replaces this version ([install.md](install.md#update)). It
exits with the installer's status. `--check` only says whether a later release is out. Messages go to stderr.

```
$ speech update
speech.cpp 0.15.1 is out (this is 0.15.0); running the installer
Downloading https://github.com/nyosegawa/speech.cpp/releases/download/v0.15.1/speech-0.15.1-macos-arm64-metal.zip
...
```

A `speech` built from source or copied elsewhere is left as it is: `speech update` exits with 1 and says where it is and
how to update it (run the installer, or pull and build again). Without the network it exits with 1 and an `io` failure.

## speech serve and speech worker

```
speech serve [MODEL...] [--open] [--host 127.0.0.1] [--port 8080] [--cors-origin ORIGIN|*]...
             [--add-voice NAME=FILE]... [--device NAME] [--threads N] [--no-warmup] [request options]
speech worker MODEL [--add-voice NAME=FILE]... [--device NAME] [--threads N] [--no-warmup] [request options]
```

[server.md](server.md) and [worker.md](worker.md) describe them. `speech serve` takes one model of each task: a
synthesis, a recognition, a detection, a diarization, an enhancement and a dialogue model. The worker serves one
synthesis, recognition, enhancement or dialogue model.

A request option given as a flag is the default of every request that does not set it, in place of the model's own:
`speech serve irodori-tts-mf --steps 8` samples in 8 steps unless a request sets `steps`. A request's own value wins.
An option that no model given takes, or a value out of its range, stops the program before it serves. The worker's
`ready` and the server's `/v1/models` list the defaults given.

`speech serve` gives a flag to every model given that takes the option. With the prefix `tts.`, `asr.`, `vad.`,
`diarize.`, `enhance.` or `talk.`, the flag goes to the synthesis, recognition, detection, diarization, enhancement or
dialogue model alone, and wins over the same flag without a prefix:
`speech serve qwen3-tts-0.6b qwen3-asr-0.6b --language ja --asr.language auto`.
