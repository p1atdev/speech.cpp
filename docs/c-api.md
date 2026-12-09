# C API

This page describes the C API, `include/speech.h`, through which every program reaches the models. The header
documents each function; this page shows the shape of a program and the rules that hold across functions.

## A program

A program that speaks one sentence:

```c
#include <stdio.h>
#include "speech.h"

static int on_audio(const float * samples, size_t n, void * user_data) {
    /* n mono float samples at the model's sample rate, at least one. Returning nonzero stops the request. */
    return 0;
}

static int check(speech_status status) {
    if (status < 0) {
        const char * option = speech_last_error_option();
        fprintf(stderr, "%s (%s): %s\n", speech_status_name(status), option ? option : "-", speech_last_error());
    }
    return status >= 0;
}

int main(void) {
    speech_model * model = NULL;
    speech_request * request = NULL;
    if (check(speech_model_load("Qwen3-TTS-12Hz-0.6B-CustomVoice-Q8_0.gguf", NULL, &model)) &&
        check(speech_request_new(model, &request)) &&
        check(speech_request_set_text(request, "明日の東京は晴れです。")) &&
        check(speech_request_set_string(request, SPEECH_OPT_VOICE, "ono_anna")) &&
        check(speech_request_set_int(request, SPEECH_OPT_SEED, 42)) &&
        check(speech_synthesize(request, on_audio, NULL))) {
        const speech_result * result = speech_request_result(request);
        printf("%s, seed %lld, %llu samples\n", speech_stop_name(speech_result_stop(result)),
               (long long) speech_result_seed(result), (unsigned long long) speech_result_samples(result));
    }
    speech_request_free(request);
    speech_model_free(model);
    return 0;
}
```

A recognition of mono samples at any rate, with the times of its segments:

```c
if (check(speech_model_load("parakeet-tdt_ctc-0.6B-ja-F16.gguf", NULL, &model)) &&
    check(speech_request_new(model, &request)) &&
    check(speech_request_set_audio(request, samples, n_samples, 48000)) &&
    check(speech_request_set_bool(request, SPEECH_OPT_TIMESTAMPS, 1)) &&
    check(speech_transcribe(request))) {
    const speech_result * result = speech_request_result(request);
    for (size_t i = 0; i < speech_result_segment_count(result); i++) {
        double start, end;
        const char * text;
        speech_result_segment(result, i, &start, &end, &text);
        printf("%.2f %.2f %s\n", start, end, text);
    }
}
```

The regions of a recording where someone speaks, each a segment with an empty text, of 10 s at most:

```c
if (check(speech_model_load("silero-vad-309K-v6.2-F32.gguf", NULL, &model)) &&
    check(speech_request_new(model, &request)) &&
    check(speech_request_set_audio(request, samples, n_samples, 48000)) &&
    check(speech_request_set_float(request, SPEECH_OPT_MAX_SPEECH_DURATION_S, 10)) &&
    check(speech_detect(request))) {
    const speech_result * result = speech_request_result(request);
    for (size_t i = 0; i < speech_result_segment_count(result); i++) {
        double start, end;
        speech_result_segment(result, i, &start, &end, NULL);
        printf("%.3f %.3f\n", start, end);
    }
}
```

The same regions while the audio arrives, as from a microphone, in pieces of any size at any rate:

```c
speech_detection * detection = NULL;
size_t given = 0;
if (check(speech_request_new(model, &request)) &&
    check(speech_request_set_int(request, SPEECH_OPT_MIN_SILENCE_DURATION_MS, 500)) &&
    check(speech_detection_start(request, 48000, &detection))) {
    while (next_piece(&samples, &n_samples)) {  /* the caller's audio, at 48 kHz */
        check(speech_detection_push(detection, samples, n_samples));
        double start, end;
        int kept = 0;
        if (speech_detection_speaking(detection, &start, &kept) && kept) { /* someone speaks, from start */ }
        for (; given < speech_detection_region_count(detection); given++) {
            speech_detection_region(detection, given, &start, &end);
            printf("%.3f %.3f\n", start, end);  /* an utterance has ended */
        }
    }
    check(speech_detection_end(detection));  /* and gives the regions left */
}
speech_detection_free(detection);
```

Who speaks where in a recording, each speaker's segments in order of their starts:

```c
if (check(speech_model_load("Nemotron-3-Diarization-99M-Q8_0.gguf", NULL, &model)) &&
    check(speech_request_new(model, &request)) &&
    check(speech_request_set_audio(request, samples, n_samples, 48000)) &&
    check(speech_diarize(request))) {
    const speech_result * result = speech_request_result(request);
    for (size_t i = 0; i < speech_result_segment_count(result); i++) {
        double start, end;
        speech_result_segment(result, i, &start, &end, NULL);
        printf("%.2f %.2f speaker %d\n", start, end, speech_result_segment_speaker(result, i));
    }
}
```

The library never reaches the network: a program passes a model file's path. `speech pull NAME` fetches a model of
the catalog and prints its path.

Link `libspeech` from a release archive ([install.md](install.md#release-archives)). On Windows, define `SPEECH_SHARED`
and link `speech.lib`. Inside this CMake project, link the target `speech` (shared) or `speech-static`.

## Functions

- **Loading.** `speech_model_load()` loads a model from its one GGUF file, which holds its codec. A file made for a
  later release is refused with a message that names the release that reads it. Its parameters, from
  `speech_load_params_new()` or NULL for the defaults, are the same for every family:
  - the device: `auto` (the default: the first GPU, or the CPU when there is none), `gpu`, `cpu`, or a device's name,
    compared without case. A device asked for by `gpu` or by name that is missing or does not start is an error; no
    other device takes its place.
  - the CPU's threads, for whatever runs on the CPU. The default is the machine's performance cores, or its physical
    cores where the system does not tell them apart. On Linux it counts only the cores the process may run on
    (`taskset`, a container's cpuset) and at most the whole CPUs of a container's CPU limit. The WebAssembly build
    ([browser.md](browser.md)) computes on one thread and refuses more; its build with threads uses 4 by default and at
    most the browser's logical processors.
  - a warm-up that runs a short request while the model loads, so that a GPU compiles its kernels before the first
    request. It is off by default; `speech worker` and `speech serve` turn it on.
- **Model information.** `speech_model_info_open()` reads what a model file says of its model from its metadata,
  without its weights or a device: its identity, architecture and layout, task and sample rate, a dialogue model's frame
  (`speech_model_info_frame_samples()`), languages, voices, whether it takes voice files, the codec they must carry and
  whether a recording alone makes one, the longest text, the options it takes, its sizes, and every metadata entry.
  `speech_model_get_info()` gives the same for a loaded model, with the device, the threads in effect and the
  voices added. `speech_model_info_text_tokens()` counts a text's tokens as a synthesis counts them against the longest
  text, so that a caller can split a long text first. `speech_model_info_json()` writes the whole as one JSON object
  (below).
- **Quantizing.** `speech_quantize()` writes a model file of F32 weights in F16, Q8_0, Q6_K, Q5_K, Q4_K or IQ4_NL, on
  the CPU, as `speech quantize` does ([cli.md](cli.md#speech-quantize)). Nemotron 3.5 Transcribe takes F16, Q8_0 and
  IQ4_NL, and every other model every type but IQ4_NL. The files of Silero VAD and RE-USE are F32 alone, and are
  refused.
- **Voices.** `speech_voice_add()` adds a voice to a loaded model from a voice file, or from a reference WAVE file at any
  rate where `speech_model_info_voice_recordings()` says so. `speech_voice_make()` writes a voice file from a reference,
  reading only the codec from the model file. `speech_voice_make_from()` writes one from the parameters
  `speech_voice_params_new()` makes: several references (`speech_voice_params_add_reference()`), another loudness
  (`speech_voice_params_set_loudness()`) or the recordings' own (`speech_voice_params_keep_loudness()`), or a
  speaker-inversion embedding instead (`speech_voice_params_set_embedding()`); for Drama 3, each reference's words
  (`speech_voice_params_set_transcript()`), voice files made before (`speech_voice_params_add_voice()`) and the speaker
  each reference or voice file is given (`speech_voice_params_set_speaker()`). A model that takes no voice files answers
  all three with `SPEECH_ERROR_UNSUPPORTED` ([models/irodori-tts.md](models/irodori-tts.md#voices),
  [models/drama3.md](models/drama3.md#voices)).
- **Requests.** `speech_request_new()` makes a request for one model. It takes a text (`speech_request_set_text()`) or
  audio (`speech_request_set_audio()`), and options through the setter of each option's type. A synthesis model that
  continues speech, `irodori-tts-v5`, takes both: the audio it continues, with that audio's text as the option
  `original_text` ([models/irodori-tts.md](models/irodori-tts.md#continuing-speech)). `speech_synthesize()`
  passes the audio to its callback as it is made, `speech_transcribe()` recognizes the whole audio at once,
  `speech_detect()` finds where someone speaks in it, `speech_diarize()` who speaks where, and `speech_enhance()` passes
  the audio with its noise and other degradations removed to its callback as each part of it settles. A model does one
  task, and the calls of the others are `unsupported`; a dialogue model takes no request of its own, and holds
  conversations instead (below).
- **Progress and cancelling.** `speech_request_set_progress()` gives a callback that hears how far a request has come
  while it passes no audio. `speech_request_cancel()` stops a request, from any thread, at the next audio, step or
  stage; a request cancelled before it runs returns at once. A cancelled request returns `SPEECH_CANCELLED`.
- **Detections of audio that arrives.** `speech_detection_start()` starts a detection with a request's options and the
  rate of the audio to come; `speech_detection_push()` gives it samples, `speech_detection_end()` ends the audio, and
  `speech_detection_region_count()`, `speech_detection_region()`, `speech_detection_speaking()` and
  `speech_detection_ending()` read what it has found so far ([below](#detections)).
- **Diarizations of audio that arrives.** `speech_diarization_start()`, `speech_diarization_push()` and
  `speech_diarization_end()` do the same with a diarization model, and `speech_diarization_segment_count()`,
  `speech_diarization_segment()`, `speech_diarization_settled()` and `speech_diarization_speaking()` read what it has
  found so far ([below](#diarizations)).
- **Enhancements of audio that arrives.** `speech_enhancement_start()` starts an enhancement with a request's options,
  the rate of the audio to come and the callback that takes the enhanced audio; `speech_enhancement_push()` gives it
  samples and `speech_enhancement_end()` ends the audio ([below](#enhancements)).
- **Conversations.** `speech_dialogue_start()` starts a conversation with a dialogue model, such as Haru, with a
  request's options, the rate of the audio the model hears and the callback that takes the model's frames;
  `speech_dialogue_push()` gives it what the model hears and `speech_dialogue_end()` ends it ([below](#conversations)).
- **Results.** `speech_request_result()` gives what a request that returned `SPEECH_OK` or `SPEECH_CANCELLED` did:
  - why it stopped: `complete`, `max_seconds`, `model_limit` or `cancelled`;
  - for a synthesis or an enhancement, the samples it passed;
  - for a synthesis, the seed: the request's, or one the library drew from 0 to 2^53 - 1, with which the same request
    repeats its audio on the same device;
  - for a detection, the regions as its segments, each with an empty text, and no result text;
  - for a diarization, the segments the same way, each with its speaker (`speech_result_segment_speaker()`);
  - for a recognition, the text; its segments and tokens when the request set `timestamps`; its segments with their
    speakers when it set `speakers`; why it has none (`speech_result_untimed()`) where the model cannot time its text;
    and the languages it heard (`speech_result_language_count()`, `speech_result_language()`), none for a model that
    names none, such as ReazonSpeech, Parakeet and Haas, and none for a cancelled request.
- **Devices.** `speech_device_count()`, `speech_device_name()`, `speech_device_description()`,
  `speech_device_get_kind()` and `speech_device_memory()` list the CPU and the GPUs a model can run on.
- **Logs.** `speech_log_set()` sends the library's messages and ggml's to a callback. Until it is called, warnings and
  errors go to stderr and the rest is dropped.

## Requests

- Each value is checked against what the model declares as it is set, and the request as a whole when it runs, before
  any work. A refused value or request is left as it was, to be fixed and run again. A request that has started its
  work runs once.
- Audio may be at any common rate. The library resamples a recording to recognize, to detect speech in or to diarize,
  a reference recording of a voice and the speech a synthesis continues, to the model's rate (`speech_model_info_sample_rate()`); the audio it makes is
  at the model's rate.
- An enhancement model has the rate 0: it enhances audio at the audio's own rate, within the range of its option `bwe`
  (8000 to 48000 Hz for `re-use`), or resampled to `bwe` where the request sets it, and passes it at that rate. Audio at
  a rate outside the range without `bwe`, or shorter than the model's STFT (20 ms for `re-use`), is `out_of_range`,
  option `audio`.
- Text is normalized as each model's official code normalizes it, so Japanese copied from a macOS file name gets the
  same tokens as typed text.
- A text longer than `speech_model_info_max_text_tokens()` is `out_of_range`, option `text`.
- Audio shorter than two of the model's mel frames (20 ms for ReazonSpeech, Parakeet and Haas) is `out_of_range`,
  option `audio`. Qwen3-ASR pads audio under 0.5 s, and Nemotron 3.5 ASR Streaming to a whole frame, so they take any.
- A recognition stops at `model_limit` when it reaches the most tokens the model writes (4096 for Qwen3-ASR) or, for
  Nemotron 3.5 Transcribe, when its text falls into a loop the model's guardrail keeps once, with the text written up to
  there.
- Audio that comes out not finite, as from extreme option values, is never passed on: the request ends with
  `out_of_range` naming no option.
- Nothing is cut short or moved to another device without the caller asking.

## Detections

A detection finds the regions of audio that arrives a piece at a time, with a detection model such as
[Silero VAD](models/silero-vad.md).

- **The regions are `speech_detect()`'s.** Once the audio has ended, they are the regions `speech_detect()` gives for all
  of it, sample for sample, however it was cut into pieces.
- **A region is given once the audio heard makes it certain**, and never changes. With `min_silence_duration_ms` at
  least twice `speech_pad_ms`, as with the defaults, that is when `min_silence_duration_ms` of silence has ended it.
  With less, its end waits on whether speech resumes within twice `speech_pad_ms`, for at most
  2 × `speech_pad_ms` + `min_speech_duration_ms` + `min_silence_duration_ms` and two of the model's chunks (64 ms for
  Silero VAD). A region that `max_speech_duration_s` cuts at an earlier silence is given at the cut at the earliest.
- **`speech_detection_speaking()`** says whether a region has begun that is not given yet, the start it will have, and
  whether it is kept, that is, certain to be given. That region is either one that has ended and whose end waits (as
  with `min_silence_duration_ms` below twice `speech_pad_ms`, or after a cut at `max_speech_duration_s`), which is kept,
  or the region under way, where someone speaks at the end of the audio heard. Speech no longer than
  `min_speech_duration_ms` makes no region, so the region under way is kept once its speech has lasted longer than
  that: with the defaults, about 250 ms after it began, long before the silence that ends it.
- **`speech_detection_ending()`** says whether the speech of that region has stopped, and the end it will have if no
  speech starts again. A caller can start on the region's audio while the silence that ends it goes on, as
  `speech serve` and `speech asr -` recognize an utterance before it is committed. Speech that starts again within the
  silence, a region that starts within twice `speech_pad_ms` and a cut at `max_speech_duration_s` give the region
  another end.
- **Any rate.** The audio is resampled to the model's rate a piece at a time, which holds back the last 4.3 ms of the
  audio pushed from 24, 44.1 or 48 kHz (8.6 ms from 8 kHz) until more arrives. The model computes a chunk (32 ms for
  Silero VAD) once its samples have arrived.
- **Refusals.** A request with audio of its own, and a rate `speech_request_set_audio()` refuses, are
  `invalid_argument` with the option `audio`; a push after the end, or after a push that failed, is `invalid_argument`. A model of another task
  is `unsupported`.
- **Threads.** A detection is used by one thread at a time. A push computes while the model does nothing else, so the
  pushes of several detections on one model and its requests wait for each other.

## Diarizations

A diarization finds who speaks where in audio that arrives a piece at a time, with a diarization model such as
`nemotron-3-diarization` ([Nemotron 3 Diarization](models/nemotron-diarization.md)).

```c
speech_diarization * diarization = NULL;
size_t given = 0;
if (check(speech_request_new(model, &request)) &&
    check(speech_diarization_start(request, 48000, &diarization))) {  /* streaming_mode low_latency */
    while (next_piece(&samples, &n_samples)) {
        check(speech_diarization_push(diarization, samples, n_samples));
        double start, end;
        int speaker;
        for (; given < speech_diarization_segment_count(diarization); given++) {
            speech_diarization_segment(diarization, given, &start, &end, &speaker);
            printf("%.2f %.2f speaker %d\n", start, end, speaker);  /* a segment has ended */
        }
        for (int s = 0; s < 8; s++) {
            if (speech_diarization_speaking(diarization, s, &start)) { /* speaker s speaks, from start */ }
        }
    }
    check(speech_diarization_end(diarization));  /* and gives the segments left */
}
speech_diarization_free(diarization);
```

- **The segments are `speech_diarize()`'s.** Once the audio has ended, they are the segments `speech_diarize()` gives for
  all of it with the same options, however it was cut into pieces. Each diarization numbers its own speakers, from 0 in
  the order they first speak.
- **A segment is given once it is final**, and never changes: segments come in the order they end, not the order they
  begin. `speech_diarization_settled()` gives the time before which everything is final: every segment that ends before
  it has been given, and `speech_diarization_speaking()` gives the start of a speaker's segment that began before it and
  goes on. That time trails the audio pushed by the streaming mode's latency (1.04 s for `low_latency`), and by
  `pad_onset`, `min_duration_on` and `min_duration_off`.
- **Streaming modes.** A diarization takes `low_latency` unless the request sets `streaming_mode`; `speech_diarize()`
  takes `offline`. `speech_model_info_speakers()` gives the most speakers the model tells apart.
- **Any rate, refusals and threads** are as for detections.

## Enhancements

An enhancement passes the enhanced audio of an enhancement model, such as `re-use`, as audio that arrives a piece at a
time settles: a program that records or receives audio writes or plays the enhanced audio while more arrives.

```c
speech_request * request = NULL;
speech_enhancement * enhancement = NULL;
if (check(speech_request_new(model, &request)) &&
    check(speech_request_set_float(request, SPEECH_OPT_CHUNK_SIZE_IN_SECONDS, 2.0)) &&
    check(speech_enhancement_start(request, 48000, on_audio, &out, &enhancement))) {
    speech_request_free(request);  /* the enhancement keeps the options */
    while (/* more audio */) check(speech_enhancement_push(enhancement, samples, n_samples));
    check(speech_enhancement_end(enhancement));  /* and passes the rest */
}
speech_enhancement_free(enhancement);
```

- **The samples are `speech_enhance()`'s.** The audio passed is what `speech_enhance()` passes for the whole audio with
  the same options, bit for bit, however it was cut into pieces.
- **When audio is passed.** The model computes a chunk of `chunk_size_in_seconds` once its audio has arrived, and a
  sample is passed once the chunk that starts after it is done: between a chunk and a chunk and a hop after it arrives,
  6 to 7.5 s with the defaults of `re-use`, 5 s and 0.5. The last chunk, which ends with the audio, is computed at the end. A
  shorter chunk passes the audio sooner and hears less of it at once.
- The request's options and the rate are checked at the start; a request with audio of its own is `invalid_argument`,
  option `audio`. Audio too short for the model's STFT is refused at the end. A push or the end returns
  `SPEECH_CANCELLED` once the callback asks to stop, and the enhancement then takes no more audio.

## Conversations

A conversation holds a dialogue model, such as Haru, which listens and speaks at once: the program gives what the model
hears as it arrives, as from a microphone, and the model gives a frame of its own audio, with the text it began to say in
it, for each frame of that audio, one frame ahead of it. A program that plays the frames as they come and gives the
microphone's audio as it comes holds a conversation, the frame's length (133 ms for Haru) the only delay the model adds.

```c
static int on_frame(const float * samples, size_t n_samples, const char * text, void * user_data) {
    play(samples, n_samples);  /* 3,200 samples at 24 kHz for Haru, clamped to [-1, 1] */
    fputs(text, stdout);       /* often empty, a space where the model fell silent */
    return 0;                  /* nonzero ends the conversation */
}

speech_request * request = NULL;
speech_dialogue * dialogue = NULL;
if (check(speech_request_new(model, &request)) &&
    check(speech_request_set_string(request, SPEECH_OPT_LANGUAGE, "ja")) &&
    check(speech_request_set_string(request, SPEECH_OPT_NAME, "ハル")) &&
    check(speech_request_set_string(request, SPEECH_OPT_VOICE, "me")) &&  /* added with speech_voice_add() */
    check(speech_dialogue_start(request, 48000, on_frame, NULL, &dialogue))) {  /* runs the prompt, plays frame 0 */
    speech_request_free(request);  /* the conversation keeps the options */
    while (/* the microphone gives audio */) check(speech_dialogue_push(dialogue, samples, n_samples));
    check(speech_dialogue_end(dialogue));
}
speech_dialogue_free(dialogue);
```

- **A frame for each frame heard.** The start runs the prompt and passes the model's first frame. Each push resamples
  what it is given to the model's rate and passes a frame for each whole frame of it, before it returns; the audio short
  of a frame waits for the next push, and the end drops it.
- **Its options.** The request has no audio or text of its own. The character card, the voice, the sampling and the
  length are options (below); `max_seconds` bounds the frames a conversation gives, and a push past it is
  `out_of_range` naming `max_seconds`. A conversation holds the memory of its `max_seconds` from its start, and a start whose
  memory does not fit is `out_of_memory` naming `max_seconds`.
- **Several at once.** Each conversation holds its own state; several may run on one model, each frame computed while
  the model is held, as a request is. A conversation is used by one thread at a time.
- **Its end.** A push or the end returns `SPEECH_CANCELLED` once the callback asks to stop, the start too where it asks
  at the first frame, and the conversation then takes no more audio.

## Errors

A function that can fail returns a `speech_status`, negative for an error, whose category says what kind of failure it
is. `speech_status_name()` gives its name, `speech_last_error()` the message, and `speech_last_error_option()` the input
it concerns (an option's name, `text`, `audio`, `device`, `threads`, `name`, `path`, or a parameter's name for
`speech_voice_make()` or `speech_quantize()`), on the same thread. No C++ exception crosses the API.

| Status | Name | Meaning |
|---|---|---|
| `SPEECH_OK` | `ok` | the call did what it was asked |
| `SPEECH_CANCELLED` | `cancelled` | `speech_request_cancel()` or a callback stopped the request |
| `SPEECH_ERROR_INVALID_ARGUMENT` | `invalid_argument` | the caller's mistake: a NULL pointer, an empty text, a value of the wrong type, a required option left out, a request run again after its work |
| `SPEECH_ERROR_UNSUPPORTED` | `unsupported` | the model cannot do it: an option it does not take, at a value other than the neutral one, or the other task |
| `SPEECH_ERROR_OUT_OF_RANGE` | `out_of_range` | a value the model does not take: outside its range or choices, or a text too long |
| `SPEECH_ERROR_MODEL_FILE` | `model_file` | a model or voice file that cannot be used |
| `SPEECH_ERROR_DEVICE` | `device` | a device that is not there, does not start, or fails while it computes |
| `SPEECH_ERROR_OUT_OF_MEMORY` | `out_of_memory` | the host's or the device's memory ran out |
| `SPEECH_ERROR_IO` | `io` | a file that cannot be opened, read or written |
| `SPEECH_ERROR_INTERNAL` | `internal` | a defect of the library |

## Ownership, threads and versions

- **Ownership.** Every object the library returns is freed only through the function named for it. Every string it
  returns lives as long as the object it was read from: an information's until `speech_model_info_free()`, a result's
  until `speech_request_free()`, the version, a device's and a name's (`speech_option_name()`, `speech_status_name()`,
  `speech_stop_name()`) as long as the process, and the error message until the next call on the thread. Nothing the
  caller passes is kept after the call.
- **Freeing before the process ends.** Free every request and detection, then every model, before the program returns
  from `main()` or calls `exit()`. On Metal, a process that ends with a model
  still loaded aborts as it ends (exit status 134, `GGML_ASSERT([rsets->data count] == 0)`), after its work is done. A
  binding frees its models when the program shuts down, such as from Python's `atexit`, not only when they are
  collected.
- **Threads.** A model serves one request at a time; requests that several threads run on the same model wait for each
  other and for the pushes of its detections. A request is used by one thread at a time, but `speech_request_cancel()`
  may be called from any thread; a detection is used by one thread at a time. Information never changes once made and
  may be read from any thread. Separate models are independent.
- **Versions.** `speech_version()` gives the release the library was built from (`"0.15.0"`). `SPEECH_API_VERSION_MAJOR`
  and `SPEECH_API_VERSION_MINOR`, and `speech_api_version_major()` and `speech_api_version_minor()` for a caller that
  loads the library at run time, give the API's version, 4.5. The major rises when a declaration changes in a way an
  existing caller notices, and the minor when a function, an option or an enum value is added; the header says the
  version that added each. A program built against M.m runs against a library of the same major version and a minor
  version of m or more. The shared library's SOVERSION is the major version (`libspeech.4.dylib`, `libspeech.so.4`).

## Options

What a request may ask of a model is one vocabulary of options (`speech_option`), each with a name in snake_case
(`speech_option_name()`, `speech_option_from_name()`) and one type. Every entry point uses the same name: a member of the
worker's messages and the server's speech request, and a flag in kebab-case on the command line (`--duration-scale`).
Each model takes some of them, with ranges and defaults from its file, and `speech info MODEL` lists them.

| Option | Type | Neutral | Taken by |
|---|---|---|---|
| `voice` | string | none | [Qwen3-TTS](models/qwen3-tts.md#options), [Irodori-TTS](models/irodori-tts.md#options), [Drama 3](models/drama3.md#options); required; Haru, a voice added from a recording or a voice file |
| `language` | string | `auto` | every model but Silero VAD, Nemotron 3 Diarization and RE-USE, which take `auto` alone |
| `seed` | int | none | Qwen3-TTS, Irodori-TTS, Drama 3, Haru |
| `speed`, `seconds`, `duration_scale`, `steps` | float, float, float, int | 1, none, 1, none | Irodori-TTS |
| `voice_caption`, `original_text` | string | `""` | `irodori-tts-v5` |
| `max_seconds` | float | none | Qwen3-TTS, Drama 3 (each chunk of a long text), Haru (a conversation) |
| `timestamps` | bool | false | [ReazonSpeech](models/reazonspeech.md#options), [Parakeet](models/parakeet.md#options), [Haas](models/haas.md#options), [Nemotron 3.5 ASR Streaming](models/nemotron-asr-streaming.md#options), [Nemotron 3.5 Transcribe](models/nemotron-transcribe.md#options), [Cohere Transcribe](models/cohere-transcribe.md#options) |
| `prompt` | string | `""` | [Qwen3-ASR](models/qwen3-asr.md#options), [Nemotron 3.5 Transcribe](models/nemotron-transcribe.md#options) |
| `draft` | string | `""` | [Qwen3-ASR](models/qwen3-asr.md#options) |
| `decoding` | string | none | `reazonspeech-v2` ([ReazonSpeech](models/reazonspeech.md#options)) |
| `decode_on_cpu` | bool | none | [ReazonSpeech](models/reazonspeech.md#options), [Parakeet](models/parakeet.md#options), [Haas](models/haas.md#options), [Nemotron 3.5 ASR Streaming](models/nemotron-asr-streaming.md#options) |
| `experts_on_cpu` | bool | true | [Drama 3](models/drama3.md#devices-and-memory), [Nemotron 3.5 Transcribe](models/nemotron-transcribe.md#devices-and-memory), [Haru](models/haru.md#devices-and-memory) (`haru-122b-preview`) |
| `do_sample`, `top_k`, `top_p`, `temperature`, `repetition_penalty` | bool, int, float, float, float | none | Qwen3-TTS; `top_k`, `top_p` and `temperature` also Drama 3 and Haru |
| `code_predictor_do_sample`, `code_predictor_top_k`, `code_predictor_top_p`, `code_predictor_temperature` | bool, int, float, float | none | Qwen3-TTS |
| `instructions` | string | `""` | `qwen3-tts-1.7b`, Irodori-TTS |
| `cfg_scale_text`, `cfg_scale_speaker`, `cfg_guidance_mode`, `cfg_min_t`, `cfg_max_t`, `truncation_factor`, `rescale_k`, `rescale_sigma`, `speaker_uncond_mode`, `sway_coeff`, `speaker_kv_scale`, `speaker_kv_min_t`, `speaker_kv_max_layers`, `cfg_scale_instructions` | float, but `cfg_guidance_mode` and `speaker_uncond_mode` string and `speaker_kv_max_layers` int | none | `irodori-tts`, `irodori-tts-large`, `irodori-tts-v5` |
| `cfg_scale_voice_caption`, `cfg_min_t_voice_caption`, `cfg_min_t_instructions`, `cfg_scale_tag`, `cfg_min_t_tag` | float | none | `irodori-tts-v5` |
| `keep_tail`, `tail_window_size`, `tail_std_threshold`, `tail_mean_threshold` | bool, int, float, float | none | Irodori-TTS |
| `threshold`, `min_speech_duration_ms`, `min_silence_duration_ms`, `speech_pad_ms`, `max_speech_duration_s` | float, int, int, int, float | none | [Silero VAD](models/silero-vad.md#options) |
| `streaming_mode`, `spkcache_len`, `fifo_len`, `chunk_len`, `chunk_right_context`, `spkcache_update_period` | string, then int | none | [Nemotron 3 Diarization](models/nemotron-diarization.md#streaming-modes) |
| `onset`, `offset`, `pad_onset`, `pad_offset`, `min_duration_on`, `min_duration_off` | float | none | [Nemotron 3 Diarization](models/nemotron-diarization.md#options) |
| `speakers` | bool | false | [Nemotron 3.5 Transcribe](models/nemotron-transcribe.md#options) |
| `keywords`, `keywords_alpha`, `keywords_guard` | string, float, bool | `""` for `keywords` | [Haas](models/haas.md#a-custom-vocabulary) |
| `chunk_size_in_seconds`, `hop_length_portion`, `bwe` | float, float, int | none | [RE-USE](models/re-use.md#options) |
| `persona`, `name`, `gender`, `backchannel`, `other_name`, `relationship`, `situation` | string | none | [Haru](models/haru.md#the-character-card): the fields of its character card, written in the request's language; `gender` and `backchannel` take the model's choices |
| `guidance_scale`, `eop_bias`, `speak_first` | float, float, bool | none | [Haru](models/haru.md#options) |
| `chunk_size_ms` | int | none | [Nemotron 3.5 ASR Streaming](models/nemotron-asr-streaming.md#streaming) |
| `transcript_mode` | string | none | [Cohere Transcribe](models/cohere-transcribe.md#options) |

- A value at an option's neutral value is accepted by every model. Any other value of an option a model does not take is
  `unsupported`. An option whose neutral value is "none" has none.
- A string option's value is one of its choices. `voice`, `decoding`, `cfg_guidance_mode` and `speaker_uncond_mode` are
  compared with case; `language` also takes `auto` and a region or script of a choice, compared without case.
- A number outside the range is `out_of_range`.
- An option "steers" when it changes what the model does. A language that is only "checked" is compared with the model's
  languages and then not used.
- A required option left out is `invalid_argument` when the request runs.

## Model information as JSON

`speech_model_info_json()` writes one object, its members in this order. A member that does not apply is left out rather
than null. `speech info --json` prints it, the worker's `ready` and `info` carry it as `model`, and the server's model
object as `speech`, so every program that shows a model shows the same. This is `Qwen3-TTS-12Hz-0.6B-CustomVoice-Q8_0.gguf`
loaded on Metal, with two of its nine voices and four of its options shown:

```json
{
  "name": "Qwen3-TTS-12Hz-0.6B-CustomVoice",
  "organization": "Qwen",
  "basename": "Qwen3-TTS-12Hz",
  "size_label": "0.6B",
  "finetune": "CustomVoice",
  "license": "Apache-2.0",
  "source": {"repository": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "revision": "85e237c12c027371202489a0ec509ded67b5e4b5"},
  "weight_type": "Q8_0",
  "architecture": "qwen3-tts",
  "layout": 1,
  "task": "synthesis",
  "sample_rate": 24000,
  "incremental": true,
  "languages": ["de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"],
  "voices": [
    {"name": "aiden", "language": "en", "gender": "male", "description": "Sunny American male voice."},
    {"name": "ono_anna", "language": "ja", "gender": "female", "description": "Playful Japanese female voice."}
  ],
  "voice_files": false,
  "voice_recordings": false,
  "max_text_tokens": 24565,
  "options": [
    {"name": "voice", "type": "string", "required": true, "steers": true, "choices": ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]},
    {"name": "seed", "type": "int", "required": false, "steers": true, "minimum": 0, "maximum": 9007199254740991},
    {"name": "max_seconds", "type": "float", "required": false, "steers": true, "exclusive_minimum": 0, "maximum": 655.36},
    {"name": "temperature", "type": "float", "required": false, "steers": true, "default": 0.9, "exclusive_minimum": 0}
  ],
  "file_bytes": 1213534464,
  "weight_bytes": 1208175044,
  "device": "MTL0",
  "threads": 0
}
```

- `organization` to `weight_type` are the model's identity, from the general keys of its file.
  `finetune` and `version` are left out for a model whose name has none. `source` is the repository the file was
  converted from and the revision. `weight_type` is the type that holds most of the weights: `F32`, `F16`, `Q8_0`,
  `Q6_K`, `Q5_K`, `Q4_K` or `IQ4_NL`.
- `architecture` is the family: `qwen3-tts`, `irodori-tts`, `drama3`, `fastconformer`, `qwen3-asr`,
  `nemotron-transcribe`, `cohere-transcribe`, `silero-vad`, `sortformer`, `semamba` or `haru`. `layout` is the version of the family's file
  layout. `task` is `synthesis`, `recognition`, `detection`, `diarization`, `enhancement` or `dialogue`; a detection,
  diarization or enhancement model's `languages` is empty, an enhancement model's `sample_rate` is 0, a diarization
  model's `speakers` follows `max_text_tokens`'s place, the most speakers it tells apart, and a dialogue model's
  `frame_samples` follows it, the samples of a frame.
- `incremental` is true for a model that passes audio while it still makes the rest (Qwen3-TTS, Drama 3), so that its first
  audio does not wait on the length of the text, and false for one that makes a request's whole speech before it decodes
  it (Irodori-TTS).
- Each voice's `language`, `gender` and `description` are `""` where the file does not say. A voice added from a voice
  file or a recording says none, but for Drama 3, whose description names the voice's speakers (`speakers 0 and 1`). A
  model of another task than synthesis has no `voices`, `incremental` or `max_text_tokens`.
- `voice_files` is true for a model that takes voices made from recordings; `voice_codec` then follows it, the hash a
  voice file must carry. `voice_recordings` is true for a model that adds a voice from a WAVE file as well (Irodori-TTS, Haru),
  and false for one that needs a voice file (Drama 3, whose voice files hold each recording's words).
- An option has `type` (`string`, `int`, `float`, `bool`), `required`, `steers`, and where they apply `default`,
  `minimum` or `exclusive_minimum`, `maximum`, and `choices`.
- `device` and `threads` are there for a loaded model alone. `threads` is the number of CPU threads in effect for a
  model on the CPU, or for a model on a GPU that can compute part of a request on the CPU (the decoding of ReazonSpeech,
  Parakeet, Haas and Nemotron 3.5 ASR Streaming with `decode_on_cpu`, or the experts of Drama 3 and Nemotron 3.5
  Transcribe that the GPU does not hold), and 0 for a model on a GPU that computes nothing there. Setting threads is never an error, except in the WebAssembly build, which
  refuses more threads than it computes with.
