"""Checks the `speech` command line against the worker, whose protocol worker_smoke.py and worker_recognition_smoke.py
check, and checks what every subcommand shares: --version, --help, the exit codes and the form of a failure.

For every model: `speech info` in text, in JSON equal to the model information of the worker's ready (without the
device and the threads), or for a detection model the worker's refusal, and with --meta, the identity in both as the general keys of --meta give it; `speech devices` in text and JSON; usage errors (exit 2) and a library error
(exit 1, "speech: <code> (<option>): <message>"); for a model of another task than dialogue, the refusal of `speech
talk`. For a synthesis model: `speech tts`'s WAVE byte for byte against the
worker's audio of the same lines and seed, into a file, into a regular file through stdout, and appended to a file with
content and through a pipe into cat, where the header cannot be written again in place and keeps its sizes at
0xFFFFFFFF; that nothing but the WAVE reaches stdout and a failed run leaves no file; for Qwen3-TTS a stop at
--max-seconds reported on stderr, and boolean and sampling flags against the worker's members; --instructions against
the worker's member where the model takes it and its refusal where it does not; --original-audio with --original-text
against the worker's chunks before a synthesize where the model continues audio, and its refusal where it does not;
with --reference a voice file made by
`speech voice` that `speech tts` speaks with, and for a model that needs a recording's words (Drama 3), with
--transcript, one of the recording and its transcript, one of it put together as two speakers that `speech tts` speaks
a scene with, and the refusals of a recording without its transcript, of transcripts that are not one a recording and
of a recording given to --add-voice; with --embedding one made of a speaker-inversion embedding; on a model
that reads a text in one request, a text of two sentences as the worker's one request of it; and on a model that speaks
a text a sentence at a time (Irodori-TTS), a paragraph of thirty sentences in one request a sentence, whose seed
reported with -v repeats the WAVE byte for byte and which, with --asr a recognition model, is heard within
worker_client.MOST_CER, and a run with no place to cut refused, naming it. For a
recognition model: `speech asr` on WAVE files of the dumps of reference/fastconformer/dump.py or
reference/qwen3-asr/dump.py against the worker's text of the same samples, as text and as JSON with the stop and the
languages, the one qwen-asr parsed or none, and where the model takes timestamps as text with --timestamps one line per
segment and as JSON with them, the segments and tokens the worker's; and for a dump that holds requests with a forced
language and a prompt, with a decoding other than the default or with a vocabulary of its words/ as keywords, `speech asr
--language --prompt`, `speech asr --decoding` or `speech asr --keywords` against the worker's text of the same request, and as JSON its
languages; for a Nemotron 3.5 Transcribe dump
of the model card's prompt for speaker tags, `speech asr --speakers` as a line per segment with its speaker and as JSON
against the worker's end with speakers, and its refusal with --vad; and with --vad a detection model,
`speech asr --vad` on the dumps' audio joined with silences between them against the worker's ends of the regions of the
speech that `speech vad` finds, padded as transcription by regions pads them (region_cut.py), joined as transcription by
regions joins them (as JSON, with times where the model takes timestamps), and again with a longest region of 2 s, which
cuts the speech; an empty text for a file of silence, and the refusals of a
model of another task for --vad and of a detection option the model does not take. For a detection model: `speech vad`
on 32-bit float WAVE files of the dumps of reference/silero-vad/dump.py against the regions in each dump's
regions.json, the official's, with the flags of each set of options, as text and as JSON; with --split a WAVE file of
each region holding its samples as 16-bit PCM, named so that they sort in order, and the refusals of two files of one
name and of a file named as another's region in the folder, left as it was; and `speech asr` of the detection model with
--vad, refused on a file without speech. For a diarization model, given the input folders of reference/sortformer/dump.py
and run on the CPU (-- --device cpu) where the official's segments are compared exactly: `speech diarize` on 32-bit float
WAVE files of their audio against the official segments of the offline and low_latency configurations, as text, as JSON
and as RTTM, and the refusals of a streaming mode it does not have, of an option of another model, of an RTTM id with a
space and of a file that is not there, and `speech asr` of the diarization model; with --asr a recognition model and
--vad a detection model, `speech asr --diarize` on each file, whose regions and text are those without it, each region
with the speakers of `speech diarize` within it, as JSON and as the main speaker of each line of text, and on the first
file's audio as 16-bit PCM through -, each completed with the speakers of `speech diarize` in low_latency of the same
samples and each line of text beginning with its main speaker, and the refusals of --diarize without --vad and of a
model of another task. For an enhancement model, given dumps of reference/semamba/dump.py: `speech enhance` on 16-bit
WAVE files of their audio at their rates against the worker's audio of the same samples, into a file with its sizes set,
to stdout, from stdin through - and into a folder for several files; the audio of a pipe that stays open, enhanced
before it ends; --bwe's rate; the refusals (exit 2) of no -o, of -o -
or one folder for two files of one name, of an input as -o, of - with a file and of --rate without -, and (exit 1) of a
rate the model does not take, which leaves no file, a chunk shorter than its STFT and an odd byte on stdin; with --asr,
`speech asr --enhance`, and the refusal of --enhance with a model of another task; and with --vad too, `speech asr --vad
--enhance -`, whose utterances begin where those of `speech asr --vad -` begin and whose texts are those of `speech asr
--enhance` of each region of the speech `speech vad` finds, padded as transcription by regions pads it. For a dialogue model, given a dump of reference/haru/dump.py:
`speech talk` hearing its user audio as a 16-bit WAVE file, speaking first, against the worker's frames of the same
samples, seed and speak_first, into a file with its sizes set and to stdout, its text on stdout and with -o - on stderr; the refusals (exit 2) of
no -o, of no AUDIO, of --live with AUDIO, of --live with -o, of --no-warmup without --live and of -o the file heard,
which is left as it was, and (exit 1) of a file that is not there and of a max_seconds shorter than a frame, which leave
no file.

usage: python3 checks/smoke/speech_cli_smoke.py <speech> <work dir> <model.gguf> [dump folder... | --reference REF.wav [--transcript TEXT]]
                                                [--embedding E.speaker.safetensors] [--vad DETECTION.gguf] [--asr RECOGNITION.gguf]
                                                [-- load options...]
"""

import array
import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import region_cut
from worker_client import (MOST_CER, PARAGRAPH, Worker, cer, dump_requests, heard, joined_transcript, main_speaker, pcm16, read_npy, realtime_speakers, short,
                           speakers_json, speaks_by_sentence)

args = sys.argv[1:]
options = args[args.index("--") + 1:] if "--" in args else []
args = args[:args.index("--")] if "--" in args else args
reference = None
if "--reference" in args:
    at = args.index("--reference")
    reference = args[at + 1]
    del args[at:at + 2]
transcript = None
if "--transcript" in args:
    at = args.index("--transcript")
    transcript = args[at + 1]
    del args[at:at + 2]
embedding = None
if "--embedding" in args:
    at = args.index("--embedding")
    embedding = args[at + 1]
    del args[at:at + 2]
vad = None
if "--vad" in args:
    at = args.index("--vad")
    vad = args[at + 1]
    del args[at:at + 2]
recognizer = None
if "--asr" in args:
    at = args.index("--asr")
    recognizer = args[at + 1]
    del args[at:at + 2]
speech, work, model, *dumps = args
os.makedirs(work, exist_ok=True)
added = [o.split("=", 1)[0] for i, o in enumerate(options) if i > 0 and options[i - 1] == "--add-voice"]
SUBCOMMANDS = ["tts", "asr", "vad", "diarize", "enhance", "talk", "voice", "info", "devices", "models", "pull", "rm", "quantize", "update", "serve", "worker"]


def run(*command, input=None, stdout=subprocess.PIPE, code=0):
    r = subprocess.run([speech, *command], input=input, stdout=stdout, stderr=subprocess.PIPE)
    # stderr is text, whose lines end in CRLF on Windows.
    r.stderr = r.stderr.replace(b"\r\n", b"\n")
    if r.returncode != code:
        raise SystemExit(f"speech {' '.join(command)[:120]} exited with {r.returncode}, not {code}: {r.stderr.decode()[-600:]}")
    return r


def failure(r, code, option):
    """The failure a run printed, checked to be "speech: <code> (<option>): <message>"."""
    line = r.stderr.decode().strip().splitlines()[-1]
    m = re.fullmatch(r"speech: ([a-z_]+)(?: \(([^)]+)\))?: (.+)", line)
    if not m or m.group(1) != code or m.group(2) != option:
        raise SystemExit(f"expected speech: {code} ({option}): ..., got {line!r}")
    return m.group(3)


version = run("--version").stdout.decode()
assert re.fullmatch(r"speech\.cpp \d+\.\d+\.\d+, C API \d+\.\d+\n", version), version
overview = run("--help").stdout.decode()
assert all(f"\n  {s} " in overview for s in SUBCOMMANDS), overview
run(code=2)
run("nope", code=2)
for s in SUBCOMMANDS:
    assert run(s, "--help").stdout.decode().startswith(f"usage: speech {s} "), s
print(f"{version.strip()}; --help lists the subcommands and each has its own; no or an unknown subcommand exits with 2")

info = json.loads(run("info", model, "--json").stdout)
# The worker refuses a detection or diarization model, which its protocol has no messages for.
served_by_worker = info["task"] not in ("detection", "diarization")
if served_by_worker:
    bare = Worker(speech, model, ["--no-warmup"] + [o for i, o in enumerate(options) if o == "--device" or (i and options[i - 1] == "--device")])
    loaded = bare.ready["model"]
    bare.close()
    assert info == {k: v for k, v in loaded.items() if k not in ("device", "threads")}, "speech info --json differs from the worker's ready"
meta = json.loads(run("info", model, "--json", "--meta").stdout)
assert {k: v for k, v in meta.items() if k != "meta"} == info and meta["meta"]["general.architecture"] == info["architecture"], meta.keys()
assert meta["meta"]["speech.layout"] == info["layout"] and meta["meta"]["general.name"] == info["name"]
identity = ["organization", "basename", "size_label", "finetune", "version", "license"]
assert all(info.get(m) == meta["meta"].get("general." + m) for m in identity), {m: info.get(m) for m in identity}
source = info["source"]
assert meta["meta"]["general.source.repo_url"] == source["repository"], source
assert meta["meta"]["general.source.url"] == f"{source['repository']}/tree/{source['revision']}", source
# general.file_type of each weight type speech.cpp writes, as gguf-py's LlamaFileType numbers it.
assert {0: "F32", 1: "F16", 7: "Q8_0", 18: "Q6_K", 16: "Q5_K", 14: "Q4_K", 25: "IQ4_NL", 28: "IQ2_S", 39: "NVFP4"}[meta["meta"]["general.file_type"]] == info["weight_type"], info["weight_type"]
text = run("info", model, "--meta").stdout.decode()
assert text.splitlines()[0] == info["name"] and f"general.architecture = \"{info['architecture']}\"" in text, text[:300]
shown = [info[m] for m in identity if m in info] + [source["repository"], source["revision"], info["weight_type"]]
assert all(v in text.split("\n\n")[0] for v in shown), f"speech info does not show {[v for v in shown if v not in text]}"
longest = max((v for v in meta["meta"].values() if isinstance(v, list)), key=len, default=[])
if len(longest) > 8:
    assert f"({len(longest)} items)" in text, "a long array is not shortened"
devices = json.loads(run("devices", "--json").stdout)["devices"]
listed = [line.split()[0] for line in run("devices").stdout.decode().splitlines()]
assert [d["name"] for d in devices] == listed and all(d["kind"] in ("cpu", "gpu", "igpu") for d in devices), devices
print(f"info: {'the model information' if not served_by_worker else 'the worker' + chr(39) + 's model information without device and threads'}, with --meta {len(meta['meta'])} entries, the identity "
      f"{', '.join(str(v) for v in shown)} as the general keys give it; devices: {listed}")

for command in [["tts", model, "-o", "x.wav", "--steps", "4x", "あ"], ["tts", model, "あ"], ["tts", model, "-o", "x.wav", "--bogus", "あ"],
                ["tts", model, "-o", "x.wav", "--seed=abc", "あ"], ["asr", model, "--timestamps=1", "x.wav"],
                ["tts", model, "-o", "x.wav", "--do-sample=maybe", "あ"],
                ["tts", model, "-o", "x.wav", "--device", "cpu", "--device", "cpu", "あ"], ["info"], ["info", model, "--json=1"],
                ["worker", model, "--threads", "two"]]:
    r = run(*command, code=2)
    assert "Run speech " in r.stderr.decode(), r.stderr
print("usage errors: exit 2 with a pointer to --help")
r = run("worker", model, "--threads", "two", code=2)
fatal = json.loads(r.stdout)
assert fatal["type"] == "fatal" and fatal["error"]["code"] == "invalid_argument", fatal
r = run("worker", model, "--device", "no-such-device", code=1)
fatal = json.loads(r.stdout)
# The worker refuses a detection or diarization model before it touches a device.
refused = ("unsupported", None) if not served_by_worker else ("device", "device")
assert fatal["type"] == "fatal" and (fatal["error"]["code"], fatal["error"]["option"]) == refused, fatal
failure(r, *refused)
print(f"the worker's usage error and its {refused[0]} error: fatal on stdout, exit 2 and 1")
if info["task"] != "dialogue":
    # speech talk refuses a model of another task from its file, before it loads it or reads the audio.
    failure(run("talk", model, "-o", os.path.join(work, "reply.wav"), os.path.join(work, "no-such.wav"), code=1), "unsupported", None)
    print("talk of a model of another task: exit 1, unsupported")

if info["task"] == "synthesis":
    w = Worker(speech, model, options)
    # An added voice where there is one: the voice an Irodori-TTS file has of its own, none, speaks without a reference.
    voice, rate = added[0] if added else w.ready["model"]["voices"][0]["name"], info["sample_rate"]
    lines, seed = ["明日の東京は晴れです。", "二つ目の文です。"], 11
    pcm = bytearray()
    for i, line in enumerate(lines):
        w.request({"type": "synthesize", "id": str(i), "text": line, "voice": voice, "seed": seed})
        for m in w.until(str(i)):
            if m["type"] == "chunk":
                pcm += base64.b64decode(m["pcm"])
        assert m["type"] == "end", short(m)
    w.close()
    pcm = bytes(pcm)

    def wave(riff_size, data_size):
        return (b"RIFF" + struct.pack("<I", riff_size) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                + b"data" + struct.pack("<I", data_size) + pcm)

    complete, streamed = wave(36 + len(pcm), len(pcm)), wave(0xFFFFFFFF, 0xFFFFFFFF)
    stdin = ("\n".join(lines) + "\n").encode()
    command = ["tts", model, "--seed", str(seed), "--voice", voice, *options]

    def expect(name, got, want):
        if got != want:
            first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            raise SystemExit(f"{name}: {len(got)} bytes where {len(want)} were expected, first difference at byte {first}")
        print(f"{name}: {len(got)} bytes, the worker's audio")

    path = os.path.join(work, "speech-cli-smoke.wav")
    r = run(*command, "-o", path, input=stdin)
    assert r.stdout == b"", r.stdout[:100]
    with open(path, "rb") as f:
        expect("-o FILE", f.read(), complete)
    with open(path, "wb") as f:
        run(*command, "-o", "-", input=stdin, stdout=f)
    with open(path, "rb") as f:
        expect("-o - into a regular file", f.read(), complete)
    with open(path, "wb") as f:
        f.write(b"before")
    with open(path, "ab") as f:
        run(*command, "-o", "-", input=stdin, stdout=f)
    with open(path, "rb") as f:
        expect("-o - appended to a file", f.read(), b"before" + streamed)
    cat = shutil.which("cat")
    assert cat, "the pipe is checked through cat, which is not on PATH"
    reader = subprocess.Popen([cat], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    piped = bytearray()
    # cat's output is read while speech writes, or both stop once the pipe's buffer is full.
    drain = threading.Thread(target=lambda: piped.extend(reader.stdout.read()))
    drain.start()
    run(*command, "-o", "-", input=stdin, stdout=reader.stdin)
    reader.stdin.close()
    drain.join()
    reader.wait()
    expect("-o - through a pipe into cat", bytes(piped), streamed)
    os.remove(path)

    r = run("tts", model, "-o", path, "--voice", "no-such-voice", *options, "あ。", code=1)
    failure(r, "out_of_range", "voice")
    assert not os.path.exists(path), "a failed run left its WAVE file"
    print("a voice the model does not have: exit 1, speech: out_of_range (voice): ..., and no file left")
    # --instructions is the worker's member of the same name, and a model that takes no instruction refuses it.
    if any(o["name"] == "instructions" for o in info["options"]):
        told = "怒った口調で話してください。"
        w = Worker(speech, model, options)
        w.request({"type": "synthesize", "id": "i", "text": lines[0], "voice": voice, "seed": seed, "instructions": told})
        instructed = b"".join(base64.b64decode(m["pcm"]) for m in w.until("i") if m["type"] == "chunk")
        w.close()
        run("tts", model, "-o", path, "--voice", voice, "--seed", str(seed), "--instructions", told, *options, lines[0])
        with open(path, "rb") as f:
            expect("--instructions", f.read()[44:], instructed)
        os.remove(path)
    else:
        r = run("tts", model, "-o", path, "--voice", voice, "--instructions", "怒った口調で", *options, lines[0], code=1)
        failure(r, "unsupported", "instructions")
        print("--instructions on a model that takes none: exit 1, speech: unsupported (instructions): ...")
    # --original-audio is the worker's chunks before a synthesize, with --original-text its text, on a model that
    # continues audio, and a model that continues none refuses it.
    original = os.path.join(work, "speech-cli-smoke-original.wav")
    first = pcm[: len(pcm) // 2]
    with open(original, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(first)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                + b"data" + struct.pack("<I", len(first)) + first)
    if any(o["name"] == "original_text" for o in info["options"]):
        w = Worker(speech, model, options)
        w.send({"type": "chunk", "id": "o", "seq": 0, "pcm": base64.b64encode(first).decode()})
        w.request({"type": "synthesize", "id": "o", "text": lines[1], "voice": voice, "seed": seed, "original_text": lines[0],
                   "sample_rate": rate})
        continued = b"".join(base64.b64decode(m["pcm"]) for m in w.until("o") if m["type"] == "chunk")
        w.close()
        run("tts", model, "-o", path, "--voice", voice, "--seed", str(seed), "--original-audio", original, "--original-text", lines[0],
            *options, lines[1])
        with open(path, "rb") as f:
            expect("--original-audio --original-text", f.read()[44:], continued)
        os.remove(path)
        failure(run("tts", model, "-o", path, "--voice", voice, "--original-audio", original, *options, lines[1], code=1), "invalid_argument",
                "original_text")
        print("--original-audio without --original-text: exit 1, speech: invalid_argument (original_text): ...")
    else:
        r = run("tts", model, "-o", path, "--voice", voice, "--original-audio", original, "--original-text", lines[0], *options, lines[1], code=1)
        failure(r, "unsupported", "audio")
        print("--original-audio on a model that continues no audio: exit 1, speech: unsupported (audio): ...")
    os.remove(original)
    if info["architecture"] == "qwen3-tts":
        r = run("tts", model, "-o", path, "--voice", voice, "--max-seconds", "0.5", *options, lines[0])
        assert "stopped there" in r.stderr.decode(), r.stderr
        os.remove(path)
        print("--max-seconds 0.5: the stop reported on stderr, exit 0")
        # A boolean option is false with "=false"; with neither stack drawing, the seed changes nothing.
        w = Worker(speech, model, options)
        w.request({"type": "synthesize", "id": "g", "text": lines[0], "voice": voice, "seed": 1, "do_sample": False,
                   "code_predictor_do_sample": False, "max_seconds": 2})
        greedy = b"".join(base64.b64decode(m["pcm"]) for m in w.until("g") if m["type"] == "chunk")
        w.close()
        run("tts", model, "-o", path, "--voice", voice, "--seed", "2", "--do-sample=false", "--code-predictor-do-sample=false",
            "--max-seconds", "2", *options, lines[0])
        with open(path, "rb") as f:
            expect("--do-sample=false --code-predictor-do-sample=false", f.read()[44:], greedy)
        os.remove(path)
        r = run("tts", model, "-o", path, "--voice", voice, "--do-sample=false", "--temperature", "0.5", *options, lines[0], code=1)
        failure(r, "invalid_argument", "temperature")
        print("--temperature with --do-sample=false: exit 1, speech: invalid_argument (temperature): ...")
    if not speaks_by_sentence(info):
        # A text of several sentences is one request on a model that reads a text in one request.
        w = Worker(speech, model, options)
        w.request({"type": "synthesize", "id": "two", "text": lines[0] + lines[1], "voice": voice, "seed": seed})
        two = b"".join(base64.b64decode(m["pcm"]) for m in w.until("two") if m["type"] == "chunk")
        w.close()
        r = run("tts", model, "-o", path, "--voice", voice, "--seed", str(seed), *options, lines[0] + lines[1])
        assert " requests in " not in r.stderr.decode(), r.stderr
        with open(path, "rb") as f:
            expect("a text of two sentences", f.read()[44:], two)
        os.remove(path)
    else:
        # A paragraph is spoken one request a sentence, every one with the seed the first drew, which -v reports.
        again = os.path.join(work, "speech-cli-smoke-again.wav")
        r = run("tts", model, "-o", path, "--voice", voice, "-v", *options, "".join(PARAGRAPH))
        said = re.search(r"([0-9.]+) s of audio from (\d+) requests in .*, seed (\d+), complete\n", r.stderr.decode())
        assert said and int(said.group(2)) == len(PARAGRAPH), r.stderr.decode()[-400:]
        run("tts", model, "-o", again, "--voice", voice, "--seed", said.group(3), *options, "".join(PARAGRAPH))
        with open(path, "rb") as f, open(again, "rb") as g:
            assert f.read() == g.read(), f"the reported seed {said.group(3)} does not repeat the paragraph"
        heard_at = ""
        if recognizer:
            load = [o for i, o in enumerate(options) if o in ("--device", "--threads") or (i and options[i - 1] in ("--device", "--threads"))]
            error = cer("".join(PARAGRAPH), heard(speech, recognizer, path, load))
            assert error <= MOST_CER, f"the paragraph's speech is heard at a CER of {error:.2%}"
            heard_at = f", heard by {os.path.basename(recognizer)} at a CER of {error:.2%}"
        os.remove(path)
        os.remove(again)
        print(f"{len(PARAGRAPH)} sentences: {said.group(1)} s of audio in {said.group(2)} requests, the reported seed "
              f"{said.group(3)} repeating it byte for byte{heard_at}")
        run_text = "あいうえおかきくけこ" * 80
        message = failure(run("tts", model, "-o", path, "--voice", voice, *options, run_text, code=1), "out_of_range", "text")
        assert message.startswith('"' + run_text[:20]) and not os.path.exists(path), message
        print(f"a run of {len(run_text)} characters with no place to cut: exit 1, {message[:100]}")
        # A line of a space that Unicode names whitespace alone, here a no-break space, is no sentence of its own.
        run("tts", model, "-o", path, "--voice", voice, *options, "今日は晴れです。\n\u00a0\n明日も晴れです。")
        print("two sentences around a line of a no-break space: spoken")
    if reference and not info["voice_recordings"]:
        assert transcript, "a model that needs a recording's words needs --transcript beside --reference"
        made = os.path.join(work, "speech-cli-smoke.voice.gguf")
        cast = os.path.join(work, "speech-cli-smoke.cast.voice.gguf")
        failure(run("voice", model, reference, made, code=1), "invalid_argument", "transcript")
        run("voice", model, reference, made, "--transcript", transcript, "--transcript", transcript, code=2)
        run("voice", model, reference, made, "--speaker", "0", "--speaker", "1", "--transcript", transcript, code=2)
        assert not os.path.exists(made), "a refused voice file was written"
        run("voice", model, reference, made, "--transcript", transcript)
        run("voice", model, made, made, cast, "--speaker", "0", "--speaker", "1")
        run("tts", model, "-o", path, "--add-voice", f"cast={cast}", "--voice", "cast", *options, "<|speaker:0|> はい。<|speaker:1|> いいえ。")
        os.remove(path)
        message = failure(run("tts", model, "-o", path, "--add-voice", f"x={reference}", "--voice", "x", *options, lines[0], code=1),
                          "invalid_argument", "path")
        assert not os.path.exists(path), message
        os.remove(made)
        os.remove(cast)
        print("speech voice made a voice file of a recording and its transcript and put it together as two speakers, which speech tts "
              "spoke a scene with; a recording without its transcript (exit 1), transcripts or speakers not one each (exit 2) and a "
              "recording given to --add-voice (exit 1) were refused")
    elif reference:
        made = os.path.join(work, "speech-cli-smoke.voice.gguf")
        run("voice", model, reference, made)
        run("tts", model, "-o", path, "--add-voice", f"made={made}", "--voice", "made", *options, lines[0])
        os.remove(path)
        run("voice", model, reference, reference, made, "--lufs", "-23")
        run("tts", model, "-o", path, "--add-voice", f"made={made}", "--voice", "made", *options, lines[0])
        os.remove(path)
        r = run("voice", model, reference, made, "--lufs", "-23", "--keep-loudness", code=2)
        os.remove(made)
        print("speech voice made voice files of one reference and of two at -23 LUFS on the CPU, which speech tts speaks with")
    if embedding:
        made = os.path.join(work, "speech-cli-smoke.embedding.voice.gguf")
        run("voice", model, embedding, made)
        run("tts", model, "-o", path, "--add-voice", f"made={made}", "--voice", "made", *options, lines[0])
        os.remove(path)
        print("speech voice made a voice file of a speaker-inversion embedding, which speech tts speaks with")
        # A voice is one embedding: a second is a usage error, and an embedding beside a recording the library's refusal.
        run("voice", model, embedding, embedding, made, code=2)
        if reference:
            failure(run("voice", model, embedding, reference, made, code=1), "invalid_argument", "embedding")
        # Headers whose numbers would read outside the file or overflow the shape's size: offsets that wrap around
        # (Codex's case, which read 3072 bytes before the data), a negative offset, and a shape whose bytes pass 2^64.
        forged = os.path.join(work, "speech-cli-smoke.forged.speaker.safetensors")
        for shape, offsets, data in [([1, 768], [18446744073709548548, 4], b"\0" * 4), ([1, 768], [-3068, 4], b"\0" * 4),
                                     ([4611686018427387904, 4], [0, 0], b"")]:
            header = json.dumps({"speaker_embedding": {"dtype": "F32", "shape": shape, "data_offsets": offsets}}).encode()
            with open(forged, "wb") as f:
                f.write(struct.pack("<Q", len(header)) + header + data)
            failure(run("voice", model, forged, made, code=1), "invalid_argument", "embedding")
        os.remove(forged)
        os.remove(made)
        print("speech voice refused two embeddings (exit 2), an embedding with a recording and three forged headers (exit 1)")
else:
    rate = info["sample_rate"]

if info["task"] == "detection":
    # 32-bit float WAVE files hold the dumps' samples as they are, which the official's regions were found in.
    files, sets = [], []
    for d in dumps:
        data = read_npy(os.path.join(d, "audio.npy")).tobytes()
        path = os.path.join(work, os.path.basename(os.path.normpath(d)) + ".wav")
        with open(path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32)
                    + b"data" + struct.pack("<I", len(data)) + data)
        files.append(path)
        with open(os.path.join(d, "regions.json"), encoding="utf-8") as f:
            sets.append(json.load(f))
    for name in sets[0]:
        options_of = sets[0][name]["options"]
        flags = [x for k, v in options_of.items() for x in (f"--{k.replace('_', '-')}", str(v))]
        lines = [line.split("\t") for line in run("vad", model, *flags, *options, *files).stdout.decode().splitlines()]
        want = [[f, f"{start / rate:.3f}", f"{end / rate:.3f}"] for f, s in zip(files, sets) for start, end in s[name]["regions"]]
        assert lines == want, (name, lines[:3], want[:3])
        got = [json.loads(line) for line in run("vad", model, "--format", "json", *flags, *options, *files).stdout.decode().splitlines()]
        assert [g["file"] for g in got] == files, got
        assert all([[round(r["start"] * rate), round(r["end"] * rate)] for r in g["regions"]] == s[name]["regions"] for g, s in zip(got, sets)), name
    print(f"vad: {len(files)} files with {len(sets[0])} sets of options, the official's regions as text and as JSON")
    # --split writes each region of the first set of options as a 16-bit WAVE file holding the region's samples, scaled
    # by 32768 and rounded half away from zero, as the reader scales them.
    split = os.path.join(work, "speech-cli-smoke-split")
    shutil.rmtree(split, ignore_errors=True)
    flags = [x for k, v in sets[0][next(iter(sets[0]))]["options"].items() for x in (f"--{k.replace('_', '-')}", str(v))]
    got = [json.loads(line) for line in run("vad", model, "--format", "json", "--split", split, *flags, *options, *files).stdout.decode().splitlines()]
    names = sorted(os.listdir(split))
    # Each file's regions sort in their order; the files' own names sort as they will.
    for g in got:
        stem = os.path.splitext(os.path.basename(g["file"]))[0]
        want_names = [f"{stem}-{str(k + 1).zfill(len(str(len(g['regions']))))}.wav" for k in range(len(g["regions"]))]
        assert sorted(want_names) == want_names and all(n in names for n in want_names), (stem, want_names[:3])
    assert len(names) == sum(len(g["regions"]) for g in got), names[:5]
    for g, d in zip(got, dumps):
        samples = read_npy(os.path.join(d, "audio.npy"))
        stem = os.path.splitext(os.path.basename(g["file"]))[0]
        for k, region in enumerate(g["regions"]):
            name = os.path.join(split, f"{stem}-{str(k + 1).zfill(len(str(len(g['regions']))))}.wav")
            with open(name, "rb") as f:
                data = f.read()
            assert data[:4] == b"RIFF" and struct.unpack("<HHIIHH", data[20:36]) == (1, 1, rate, rate * 2, 2, 16), name
            cut = samples[round(region["start"] * rate):round(region["end"] * rate)]
            want = [max(-32768, min(32767, int(math.copysign(math.floor(abs(x) * 32768 + 0.5), x)))) for x in cut]
            assert array.array("h", data[44:]).tolist() == want, name
    print(f"vad --split: {len(names)} WAVE files holding the regions' samples, named so that they sort in order")
    shutil.rmtree(split)
    twin = os.path.join(work, "speech-cli-smoke-twin")
    os.makedirs(twin, exist_ok=True)
    shutil.copy(files[0], os.path.join(twin, os.path.basename(files[0])))
    run("vad", model, "--split", split, *options, files[0], os.path.join(twin, os.path.basename(files[0])), code=2)
    shutil.rmtree(twin)
    # A file named as another's region, in the folder of --split, is refused before it is written over.
    g = next(g for g in got if g["regions"])
    alias = os.path.join(work, "speech-cli-smoke-alias")
    os.makedirs(alias, exist_ok=True)
    first = os.path.join(alias, "a.wav")
    second = os.path.join(alias, f"a-{'1'.zfill(len(str(len(g['regions']))))}.wav")
    shutil.copy(g["file"], first)
    shutil.copy(g["file"], second)
    with open(second, "rb") as f:
        kept = f.read()
    run("vad", model, "--split", alias, *flags, *options, first, second, code=2)
    with open(second, "rb") as f:
        assert f.read() == kept, "vad --split wrote over a file it was given"
    shutil.rmtree(alias)
    print("vad --split with two files of one name, and with a file named as another's region in its folder: exit 2")
    silence = os.path.join(work, "speech-cli-smoke-silence.wav")
    with open(silence, "wb") as f:
        data = bytes(4 * rate)
        f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32)
                + b"data" + struct.pack("<I", len(data)) + data)
    failure(run("asr", model, "--vad", model, *options, silence, code=1), "unsupported", None)
    os.remove(silence)
    print("asr of a detection model with --vad, on a file without speech: exit 1, unsupported")
    failure(run("vad", model, "--threshold", "2", *options, files[0], code=1), "out_of_range", "threshold")
    failure(run("vad", model, "--language", "ja", *options, files[0], code=1), "unsupported", "language")
    failure(run("vad", model, *options, os.path.join(work, "no-such.wav"), code=1), "io", "audio")
    print("a threshold above 1, a language and a file that is not there: exit 1 with the library's form")
    for path in files:
        os.remove(path)
elif info["task"] == "diarization":
    files, official = [], []
    for d in dumps:
        data = read_npy(os.path.join(d, "audio.npy")).tobytes()
        path = os.path.join(work, os.path.basename(os.path.normpath(d)) + ".wav")
        with open(path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32)
                    + b"data" + struct.pack("<I", len(data)) + data)
        files.append(path)
        modes = {}
        for mode in ("offline", "low_latency"):
            with open(os.path.join(d, mode, "meta.json"), encoding="utf-8") as f:
                per_speaker = json.load(f)["segments"]
            modes[mode] = sorted((start, speaker, end) for speaker, segments in enumerate(per_speaker) for start, end in segments)
        official.append(modes)
    for mode in ("offline", "low_latency"):
        flags = [] if mode == "offline" else ["--streaming-mode", mode]
        lines = [line.split("\t") for line in run("diarize", model, *flags, *options, *files).stdout.decode().splitlines()]
        want = [[f, f"{start:.3f}", f"{end:.3f}", str(speaker)] for f, o in zip(files, official) for start, speaker, end in o[mode]]
        assert lines == want, (mode, lines[:3], want[:3])
        got = [json.loads(line) for line in run("diarize", model, "--format", "json", *flags, *options, *files).stdout.decode().splitlines()]
        assert [g["file"] for g in got] == files, got
        assert all([(x["start"], x["speaker"], x["end"]) for x in g["segments"]] == o[mode] for g, o in zip(got, official)), mode
        rttm = [line.split() for line in run("diarize", model, "--format", "rttm", *flags, *options, *files).stdout.decode().splitlines()]
        want = [["SPEAKER", os.path.splitext(os.path.basename(f))[0], "1", f"{start:.3f}", f"{end - start:.3f}", "<NA>", "<NA>", f"speaker_{speaker}",
                 "<NA>", "<NA>"] for f, o in zip(files, official) for start, speaker, end in o[mode]]
        assert rttm == want, (mode, rttm[:2], want[:2])
    print(f"diarize: {len(files)} files, the official's segments in offline and low_latency as text, as JSON and as RTTM")
    failure(run("diarize", model, "--streaming-mode", "slow", *options, files[0], code=1), "out_of_range", "streaming_mode")
    failure(run("diarize", model, "--threshold", "0.5", *options, files[0], code=1), "unsupported", "threshold")
    spaced = os.path.join(work, "a recording.wav")
    shutil.copy(files[0], spaced)
    run("diarize", model, "--format", "rttm", *options, spaced, code=2)
    os.remove(spaced)
    failure(run("diarize", model, *options, os.path.join(work, "no-such.wav"), code=1), "io", "audio")
    failure(run("asr", model, *options, files[0], code=1), "unsupported", None)
    print("a streaming mode the model does not have, Silero VAD's threshold, an RTTM id with a space (exit 2), a file that is not there "
          "and asr of a diarization model: exit 1 with the library's form")
    if recognizer and vad:
        # asr --diarize: each region of a file with the speakers of speech diarize within it, the same regions and text as
        # without it; and a stream whose completed carry those of speech diarize in low_latency of the same samples.
        regions = 0
        for path in files:
            whole = [(x["start"], x["end"], x["speaker"]) for x in json.loads(run("diarize", model, "--format", "json", *options, path).stdout)["segments"]]
            asked = ["asr", recognizer, "--vad", vad, "--diarize", model]
            got = json.loads(run(*asked, "--format", "json", *options, path).stdout)
            plain = json.loads(run("asr", recognizer, "--vad", vad, "--format", "json", *options, path).stdout)
            assert got["text"] == plain["text"], (got, plain)
            lines = [line.split("\t") for line in run(*asked, *options, path).stdout.decode().splitlines()]
            assert len(lines) == len(got["regions"]), (lines, got["regions"])
            regions += len(lines)
            for region, line in zip(got["regions"], lines):
                assert region["speakers"] == speakers_json(whole, region["start"], region["end"]), (region, whole)
                main = main_speaker(region["speakers"])
                assert line == [path, f"{region['start']:.3f}", f"{region['end']:.3f}", "-" if main is None else str(main), region["text"]], line
        assert regions, "no file has a region"
        pcm = pcm16(read_npy(os.path.join(dumps[0], "audio.npy")).tolist()) + bytes(2 * 2 * rate)
        heard_file = os.path.join(work, "heard.wav")
        with open(heard_file, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, 2 * rate, 2, 16) + b"data"
                    + struct.pack("<I", len(pcm)) + pcm)
        streamed = [(x["start"], x["end"], x["speaker"]) for x in
                    json.loads(run("diarize", model, "--streaming-mode", "low_latency", "--format", "json", *options, heard_file).stdout)["segments"]]
        os.remove(heard_file)
        events = [json.loads(line) for line in run(*asked, "--format", "json", "--rate", str(rate), *options, "-", input=pcm).stdout.decode().splitlines()]
        started = {e["item_id"]: e["audio_start_ms"] for e in events if e["type"] == "input_audio_buffer.speech_started"}
        stopped = {e["item_id"]: e["audio_end_ms"] for e in events if e["type"] == "input_audio_buffer.speech_stopped"}
        completed = [e for e in events if e["type"] == "conversation.item.input_audio_transcription.completed"]
        assert completed, events[:3]
        for e in completed:
            assert e["speakers"] == realtime_speakers(streamed, started[e["item_id"]], stopped[e["item_id"]]), (e, streamed)
        lines = [line.split("\t", 1) for line in run(*asked, "--rate", str(rate), *options, "-", input=pcm).stdout.decode().splitlines()]
        mains = [main_speaker(speakers_json(streamed, started[e["item_id"]] / 1000, stopped[e["item_id"]] / 1000)) for e in completed]
        assert lines == [["-" if n is None else str(n), e["transcript"]] for n, e in zip(mains, completed)], (lines, mains)
        print(f"asr --diarize: {regions} regions of {len(files)} files with the speakers of speech diarize, and {len(completed)} utterances "
              "of - with those of its low_latency, in JSON and as the main speaker of each line of text")
        run("asr", recognizer, "--diarize", model, *options, files[0], code=2)
        run("asr", recognizer, "--vad", vad, "--diarize", vad, *options, files[0], code=2)
        print("asr --diarize without --vad, and of a detection model: exit 2")
    for path in files:
        os.remove(path)
elif info["task"] == "enhancement":
    # The dumps of reference/semamba/dump.py, as 16-bit WAVE files at their own rates: the enhancement model takes any rate
    # within its range and passes its audio at the same.
    files, pcms, rates = [], [], []
    for d in dumps:
        with open(os.path.join(d, "meta.json")) as f:
            at = json.load(f)["rate"]
        pcm = pcm16(read_npy(os.path.join(d, "audio.npy")))
        path = os.path.join(work, os.path.basename(os.path.normpath(d)) + ".wav")
        with open(path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, at, at * 2, 2, 16)
                    + b"data" + struct.pack("<I", len(pcm)) + pcm)
        files.append(path)
        pcms.append(pcm)
        rates.append(at)

    def wave_of(data, at):
        assert data[:4] == b"RIFF" and data[36:40] == b"data" and struct.unpack("<I", data[24:28])[0] == at, data[:44]
        return data[44:]

    w = Worker(speech, model, options)
    worker_audio = []
    for k, (pcm, at) in enumerate(zip(pcms, rates)):
        w.request({"type": "chunk", "id": str(k), "seq": 0, "pcm": base64.b64encode(pcm).decode()})
        w.send({"type": "enhance", "id": str(k), "sample_rate": at})
        got = b"".join(base64.b64decode(m["pcm"]) for m in w.until(str(k)) if m["type"] == "chunk")
        worker_audio.append(got)
    w.close()
    for path, at, want in zip(files, rates, worker_audio):
        out = os.path.join(work, "enhanced.wav")
        run("enhance", model, *options, "-o", out, path)
        with open(out, "rb") as f:
            data = f.read()
        assert struct.unpack("<II", data[4:8] + data[40:44]) == (36 + len(want), len(want)) and wave_of(data, at) == want, path
        streamed = run("enhance", model, *options, "-o", "-", path).stdout
        assert wave_of(streamed, at) == want, f"{path}: -o - differs from the worker's audio"
        piped = run("enhance", model, *options, "--rate", str(at), "-o", "-", "-", input=pcms[files.index(path)]).stdout
        assert wave_of(piped, at) == want, f"{path}: - differs from the worker's audio"
    print(f"enhance: {len(files)} files into a file, to stdout and from stdin (-) at their rates, the worker's audio sample for sample")
    folder = os.path.join(work, "enhanced")
    shutil.rmtree(folder, ignore_errors=True)
    run("enhance", model, *options, "-o", folder, *files)
    for path, want, at in zip(files, worker_audio, rates):
        with open(os.path.join(folder, os.path.splitext(os.path.basename(path))[0] + ".wav"), "rb") as f:
            assert wave_of(f.read(), at) == want, path
    shutil.rmtree(folder)
    print("enhance: several files into a folder, each under its own name")
    # Half a second, fewer bytes at any rate than a buffer of 64 KiB holds, written to a pipe that stays open, comes out
    # enhanced in chunks of 0.1 s before stdin ends.
    at = rates[0]
    live = subprocess.Popen([speech, "enhance", model, *options, "--chunk-size-in-seconds", "0.1", "--rate", str(at), "-o", "-", "-"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    pieces = []
    reader = threading.Thread(target=lambda: pieces.extend(iter(lambda: live.stdout.read1(65536), b"")), daemon=True)
    reader.start()
    live.stdin.write(pcms[0][:at])
    live.stdin.flush()
    deadline = time.monotonic() + 120
    while len(b"".join(pieces)) <= 44 and time.monotonic() < deadline:
        time.sleep(0.1)
    early = len(b"".join(pieces)) - 44
    live.stdin.close()
    live.wait()
    assert early > 0, "enhance -: no audio came out while stdin stayed open after half a second of it"
    print(f"enhance -: {early // 2} samples out of a pipe that stays open, before it ends")
    bwe = 8000 if rates[0] != 8000 else 16000
    data = run("enhance", model, *options, "--bwe", str(bwe), "-o", "-", files[0]).stdout
    assert struct.unpack("<I", data[24:28])[0] == bwe and len(wave_of(data, bwe)) > 0, data[:44]
    print(f"enhance --bwe {bwe}: the WAVE at {bwe} Hz")
    twin = os.path.join(work, "twin")
    os.makedirs(twin, exist_ok=True)
    shutil.copy(files[0], twin)
    for command in [["enhance", model, files[0]], ["enhance", model, "-o", "-", files[0], os.path.join(twin, os.path.basename(files[0]))],
                    ["enhance", model, "-o", work, files[0], os.path.join(twin, os.path.basename(files[0]))], ["enhance", model, "-o", files[0], files[0]],
                    ["enhance", model, "-o", "-", "-", files[0]], ["enhance", model, "--rate", "16000", "-o", "-", files[0]]]:
        run(*command, *options, code=2)
    shutil.rmtree(twin)
    high = os.path.join(work, "high.wav")
    with open(files[0], "rb") as f:
        data = bytearray(f.read())
    data[24:32] = struct.pack("<II", 96000, 192000)
    with open(high, "wb") as f:
        f.write(data)
    left = os.path.join(work, "left.wav")
    failure(run("enhance", model, *options, "-o", left, high, code=1), "out_of_range", "audio")
    assert not os.path.exists(left), "a failed run left its file"
    failure(run("enhance", model, *options, "--chunk-size-in-seconds", "0.001", "-o", left, files[0], code=1), "out_of_range", "chunk_size_in_seconds")
    failure(run("enhance", model, *options, "-o", "-", "-", input=b"\0" * 21, code=1), "invalid_argument", "audio")
    os.remove(high)
    print("enhance without -o, -o - with two files, two inputs of one name, -o an input, - with a file and --rate without -: exit 2; "
          "a rate of 96000 Hz, a chunk shorter than the STFT and an odd byte on stdin: exit 1, and no file left")
    if recognizer:
        run("asr", recognizer, "--enhance", recognizer, *options, files[0], code=2)
        enhanced_text = run("asr", recognizer, "--enhance", model, *options, files[0]).stdout.decode()
        assert enhanced_text.endswith("\n"), enhanced_text
        print(f"asr --enhance: {enhanced_text.strip()!r}; --enhance of a recognition model: exit 2")
        if vad:
            # The detection hears the audio as it arrives, so the stream's utterances are the regions of the speech `speech
            # vad` finds in it, and each utterance is recognized as `speech asr --enhance` recognizes its region alone.
            region_file = os.path.join(work, "region.wav")
            detection = ["--threshold", "0.5", "--speech-pad-ms", "300", "--min-silence-duration-ms", "500", "--max-speech-duration-s", "10"]
            for path, pcm, at in zip(files, pcms, rates):
                plain = run("asr", recognizer, "--vad", vad, "--format", "json", *detection, *options, "--rate", str(at), "-", input=pcm).stdout.decode()
                events = [json.loads(line) for line in run("asr", recognizer, "--vad", vad, "--enhance", model, "--format", "json", *detection, *options,
                                                            "--rate", str(at), "-", input=pcm).stdout.decode().splitlines()]
                starts = [e["audio_start_ms"] for e in events if e["type"] == "input_audio_buffer.speech_started"]
                assert starts == [json.loads(line)["audio_start_ms"] for line in plain.splitlines()
                                  if json.loads(line)["type"] == "input_audio_buffer.speech_started"], "the detection heard enhanced audio"
                # speech asr runs its detection on the CPU, and speech vad there finds the same speech.
                found = json.loads(run("vad", vad, "--format", "json", "--device", "cpu", *region_cut.detection_flags(0.5, 300, 500, 10),
                                       path).stdout)["regions"]
                regions = region_cut.padded([(r["start"], r["end"]) for r in found], 300, 500, len(pcm) / 2 / at)
                texts = [e["transcript"] for e in events if e["type"] == "conversation.item.input_audio_transcription.completed"]
                assert len(texts) == len(regions), (texts, regions)
                for (start, end), text in zip(regions, texts):
                    part = pcm[2 * round(start * at):2 * round(end * at)]
                    with open(region_file, "wb") as f:
                        f.write(b"RIFF" + struct.pack("<I", 36 + len(part)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, at, at * 2, 2, 16)
                                + b"data" + struct.pack("<I", len(part)) + part)
                    alone = run("asr", recognizer, "--enhance", model, *options, region_file).stdout.decode().strip()
                    assert text == alone, (start, end, text, alone)
                os.remove(region_file)
            print("asr --vad --enhance -: the regions of the audio unenhanced, each utterance the text of speech asr --enhance of its region")
    for path in files:
        os.remove(path)
elif info["task"] == "dialogue":
    # The user's audio of a dump of reference/haru/dump.py, as a 16-bit WAVE file; the model speaks first, so that it says
    # something within it.
    pcm = pcm16(read_npy(os.path.join(dumps[0], "user_audio.npy")))
    heard = os.path.join(work, "heard.wav")
    with open(heard, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                + b"data" + struct.pack("<I", len(pcm)) + pcm)

    def wave_of(data):
        assert data[:4] == b"RIFF" and data[36:40] == b"data" and struct.unpack("<I", data[24:28])[0] == rate, data[:44]
        return data[44:]

    w = Worker(speech, model, options)
    w.request({"type": "dialogue", "id": "t", "sample_rate": rate, "seed": 3, "speak_first": True})
    w.send({"type": "chunk", "id": "t", "seq": 0, "pcm": base64.b64encode(pcm).decode()})
    w.send({"type": "hang_up", "id": "t"})
    said = w.until("t")
    w.close()
    want = b"".join(base64.b64decode(m["pcm"]) for m in said if m["type"] == "chunk")
    text = "".join(m["text"] for m in said if m["type"] == "chunk")
    assert said[-1]["type"] == "end" and len(want) == (len(pcm) // 2 // info["frame_samples"] + 1) * info["frame_samples"] * 2, short(said[-1])
    reply = os.path.join(work, "reply.wav")
    r = run("talk", model, *options, "--seed", "3", "--speak-first", "-o", reply, heard)
    with open(reply, "rb") as f:
        data = f.read()
    assert struct.unpack("<II", data[4:8] + data[40:44]) == (36 + len(want), len(want)) and wave_of(data) == want, "talk's WAVE differs from the worker's frames"
    assert r.stdout.decode() == text + ("\n" if text else ""), (r.stdout, text)
    r = run("talk", model, *options, "--seed", "3", "--speak-first", "-o", "-", heard)
    assert wave_of(r.stdout) == want and text.strip() in r.stderr.decode(), "talk -o - differs from the worker's frames, or wrote its text elsewhere"
    assert text.strip(), "the model said nothing while it spoke first"
    print(f"talk: {len(want) // 2 // info['frame_samples']} frames into a file and to stdout, the worker's sample for sample, and its text {text.strip()!r}")
    for command in [["talk", model, heard], ["talk", model, "-o", reply], ["talk", model, "--live", heard], ["talk", model, "--live", "-o", reply],
                    ["talk", model, "--no-warmup", "-o", reply, heard], ["talk", model, "-o", heard, heard]]:
        run(*command, *options, code=2)
    assert os.path.getsize(heard) == 44 + len(pcm), "talk wrote over the file it was to hear"
    left = os.path.join(work, "left.wav")
    failure(run("talk", model, *options, "-o", left, os.path.join(work, "no-such.wav"), code=1), "io", "audio")
    failure(run("talk", model, *options, "--max-seconds", "0.01", "-o", left, heard, code=1), "out_of_range", "max_seconds")
    assert not os.path.exists(left), "a failed run left its file"
    os.remove(heard)
    os.remove(reply)
    print("talk without -o, without AUDIO, --live with AUDIO, --live with -o, --no-warmup without --live and -o the file heard: exit 2; a "
          "file that is not there and a max_seconds shorter than a frame: exit 1, and no file left")
elif info["task"] == "recognition":
    files, pcms = [], []
    for d in dumps:
        samples = read_npy(os.path.join(d, "audio.npy"))
        pcm = array.array("h", [max(-32768, min(32767, round(x * 32768))) for x in samples]).tobytes()
        path = os.path.join(work, os.path.basename(os.path.normpath(d)) + ".wav")
        with open(path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                    + b"data" + struct.pack("<I", len(pcm)) + pcm)
        files.append(path)
        pcms.append(pcm)
    takes = {o["name"] for o in info["options"]}
    timed = {"timestamps": True} if "timestamps" in takes else {}
    # The texts of a quantized file come from `speech asr`, which loads the model again: before the worker holds it, so
    # that a model of half the GPU's memory needs only its own.
    requests = [dump_requests(speech, model, d, options) for d in dumps]
    w = Worker(speech, model, options)

    def worker_end(id, pcm, **members):
        w.expect(id)
        for k, at in enumerate(range(0, len(pcm), 32000)):
            w.send({"type": "chunk", "id": id, "seq": k, "pcm": base64.b64encode(pcm[at:at + 32000]).decode()})
        w.send({"type": "transcribe", "id": id, "sample_rate": rate, **members})
        return w.terminal(id, "end")

    # A dump of the model card's prompt for speaker tags holds no request without the option speakers, and its audio goes
    # only with it, as worker_recognition_smoke.py and server_smoke.py send it.
    verbatim = [(f, pcm, r) for f, pcm, r in zip(files, pcms, requests) if r[0][0] != "speakers"]
    verbatim_files = [f for f, _, _ in verbatim]
    ends = [worker_end(str(i), pcm, **timed) for i, (_, pcm, _) in enumerate(verbatim)]
    # The worker's languages of each dump are the ones qwen-asr parsed, and the member is left out where there are none.
    assert [e.get("languages", []) for e in ends] == [r[0][3] for _, _, r in verbatim] and all(e.get("languages") != [] for e in ends), ends
    # The last request of each dump: its language forced and its prompt, or its decoding other than the default, where it
    # has one.
    asked = [(f, pcm, r[-1][1], r[-1][3]) for f, pcm, r in zip(files, pcms, requests)]
    asked_ends = [worker_end(f"asked-{i}", pcm, **members) for i, (f, pcm, members, _) in enumerate(asked) if members]
    w.close()

    def end_members(e):
        """The members of a worker's end that speech asr --format json writes after "file"."""
        return {k: v for k, v in e.items() if k not in ("type", "id", "_at")}

    texts = run("asr", model, *options, *verbatim_files).stdout.decode().split("\n")
    assert texts == [e["text"] for e in ends] + [""], texts
    plain = [json.loads(line) for line in run("asr", model, "--format", "json", *options, *verbatim_files).stdout.decode().splitlines()]
    assert plain == [{"file": f, **{k: v for k, v in end_members(e).items() if k not in ("segments", "tokens", "untimed")}} for f, e in zip(verbatim_files, ends)], plain[:2]
    if timed:
        rows = [line.split("\t") for line in run("asr", model, "--timestamps", *options, *verbatim_files).stdout.decode().splitlines()]
        # A line per segment, or the text with empty times where the model cannot time it.
        want_rows = [row for f, e in zip(verbatim_files, ends)
                     for row in ([[f, "", "", e["text"]]] if "untimed" in e else [[f, f"{s['start']:.3f}", f"{s['end']:.3f}", s["text"]] for s in e["segments"]])]
        assert rows == want_rows, (rows[:3], want_rows[:3])
        timed_json = run("asr", model, "--format", "json", "--timestamps", *options, *verbatim_files).stdout.decode().splitlines()
        want_json = [{"file": f, **end_members(e)} for f, e in zip(verbatim_files, ends)]
        assert [json.loads(line) for line in timed_json] == want_json, timed_json[:1]
    for (f, _, members, languages), e in zip([a for a in asked if a[2]], asked_ends):
        flags = []
        for name, value in members.items():
            flag = "--" + name.replace("_", "-")
            flags += [flag] if value is True else [flag + "=false"] if value is False else [flag, str(value)]
        text = run("asr", model, *flags, *options, f).stdout.decode()
        if members.get("speakers"):
            # A line per segment with its speaker, or the text with empty times where the model cannot time it.
            want_rows = ([[f, "", "", "-", e["text"]]] if "untimed" in e else
                         [[f, f"{s['start']:.3f}", f"{s['end']:.3f}", "-" if s["speaker"] is None else str(s["speaker"]), s["text"]] for s in e["segments"]])
            assert [line.split("\t") for line in text.splitlines()] == want_rows, (text[:300], want_rows[:2])
        else:
            assert text == e["text"] + "\n", (f, members)
        got = json.loads(run("asr", model, "--format", "json", *flags, *options, f).stdout)
        assert got == {"file": f, **end_members(e)} and got.get("languages", []) == languages, (got, languages)
        if members.get("speakers") and vad:
            run("asr", model, "--speakers", "--vad", vad, *options, f, code=2)
    print(f"asr: {len(verbatim_files)} files, the worker's texts as text and as JSON with the stop and the dumps' languages"
          + (", as segments with --timestamps and as JSON with times" if timed else "")
          + f"; {len(asked_ends)} with the flags of their options, --language and --prompt, --decoding, --keywords or --speakers, as the worker's requests "
          + "with them, --speakers as a line per segment with its speaker")
    if vad:
        # The dumps' audio joined with a second of silence after each, which the detection cuts into regions again.
        joined = b"".join(pcm + b"\0" * 2 * rate for pcm in pcms)
        long = os.path.join(work, "speech-cli-smoke-long.wav")
        silence = os.path.join(work, "speech-cli-smoke-silence.wav")
        for path, pcm in ((long, joined), (silence, b"\0" * 6 * rate)):
            with open(path, "wb") as f:
                f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                        + b"data" + struct.pack("<I", len(pcm)) + pcm)
        def milliseconds(seconds):
            """Milliseconds rounded half away from zero, as C's llround() rounds them."""
            whole = math.floor(seconds * 1000)
            return whole + (1 if seconds * 1000 - whole >= 0.5 else 0)

        # With a longest region of 8 s, and of 2 s, which cuts the speech at its pauses or within it, so that a region
        # waits for the speech after it or for the silence before its padding is known.
        counted = []
        for longest_region in (8, 2):
            detection = ["--threshold", "0.5", "--speech-pad-ms", "300", "--min-silence-duration-ms", "500", "--max-speech-duration-s", str(longest_region)]
            # speech asr runs its detection on the CPU, and speech vad there finds the same speech.
            found = json.loads(run("vad", vad, "--format", "json", "--device", "cpu", *region_cut.detection_flags(0.5, 300, 500, longest_region),
                                   long).stdout)["regions"]
            regions = region_cut.padded([(r["start"], r["end"]) for r in found], 300, 500, len(joined) / 2 / rate)
            assert len(regions) > (counted[-1] if counted else len(pcms)), (longest_region, regions)
            counted.append(len(regions))
            w = Worker(speech, model, options)
            parts = []
            for k, (start, end) in enumerate(regions):
                first = round(start * rate)
                parts.append((first / rate, worker_end(f"region-{k}", joined[2 * first:2 * round(end * rate)], **timed)))
            w.close()
            want = {"file": long, **joined_transcript(parts, bool(timed))}
            got = json.loads(run("asr", model, "--vad", vad, "--format", "json", *detection, *(["--timestamps"] if timed else []), *options, long).stdout)
            assert got == want, (longest_region, got, want)
            # The same samples as PCM on stdin: OpenAI's events of each region in order, its start and end in milliseconds,
            # and its completed with the worker's text, stop and languages of the region's samples. Read all at once, a
            # region may get no delta, and any it gets come before its completed.
            streamed = run("asr", model, "--vad", vad, "--format", "json", "--rate", str(rate), *detection, *options, "-", input=joined)
            events = [json.loads(line) for line in streamed.stdout.decode().splitlines()]
            items = list(dict.fromkeys(e["item_id"] for e in events))
            assert len(items) == len(regions), (longest_region, len(items), regions)
            for item, (start, end_s), (_, end) in zip(items, regions, parts):
                mine = [e for e in events if e["item_id"] == item]
                kinds = [e["type"].rsplit(".", 1)[1] for e in mine if not e["type"].endswith(".delta")]
                assert kinds == ["speech_started", "speech_stopped", "committed", "completed"], kinds
                first, last = round(start * rate), round(end_s * rate)
                assert mine[0]["audio_start_ms"] == milliseconds(first / rate) and mine[1]["audio_end_ms"] == milliseconds(last / rate), (mine[:2], start, end_s)
                assert all(e["delta"] for e in mine if e["type"].endswith(".delta")), mine
                done = mine[-1]
                assert done["transcript"] == end["text"] and done["stop"] == end["stop"], (done, end)
                assert [x["code"] for x in done.get("languages", [])] == end.get("languages", []), (done, end)
                assert done["usage"]["seconds"] == (last - first) / rate, (done, start, end_s)
        # A region the longest region of 2 s cut within its speech, followed by 150 ms of that speech, too short to keep, and
        # a second of silence: the stream waits until that speech is dropped and pads the region as the file does, where
        # the region after it is none.
        cuts = [r for k, r in enumerate(found) if k + 1 < len(found) and found[k + 1]["start"] - r["end"] < 0.05]
        assert cuts, found
        short = joined[:2 * round((cuts[0]["end"] + 0.15) * rate)] + b"\0" * 2 * rate
        short_path = os.path.join(work, "speech-cli-smoke-cut.wav")
        with open(short_path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(short)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                    + b"data" + struct.pack("<I", len(short)) + short)
        speech_only = json.loads(run("vad", vad, "--format", "json", "--device", "cpu", *region_cut.detection_flags(0.5, 300, 500, 2),
                                     short_path).stdout)["regions"]
        assert speech_only[-1]["end"] == cuts[0]["end"], (speech_only, cuts[0])
        want = region_cut.padded([(r["start"], r["end"]) for r in speech_only], 300, 500, len(short) / 2 / rate)
        # Fed as it is said, in pieces of 20 ms, so that the region is given before the speech after it is dropped.
        process = subprocess.Popen([speech, "asr", model, "--vad", vad, "--format", "json", "--rate", str(rate), *detection, *options, "-"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(process.stdout))
        reader.start()
        errors = []
        threading.Thread(target=lambda: errors.extend(process.stderr), daemon=True).start()
        while not any(b"reading 16-bit PCM" in line for line in errors):
            assert process.poll() is None, b"".join(errors)
            time.sleep(0.05)
        started = time.perf_counter()
        piece = rate // 50 * 2
        for k, at in enumerate(range(0, len(short), piece)):
            time.sleep(max(0.0, started + k * 0.02 - time.perf_counter()))
            process.stdin.write(short[at:at + piece])
            process.stdin.flush()
        process.stdin.close()
        reader.join()
        assert process.wait() == 0, b"".join(errors)
        events = [json.loads(line) for line in lines]
        bounds = [(e["audio_start_ms"], next(x["audio_end_ms"] for x in events if x["item_id"] == e["item_id"] and x["type"].endswith(".speech_stopped")))
                  for e in events if e["type"].endswith(".speech_started")]
        assert bounds == [(milliseconds(round(a * rate) / rate), milliseconds(round(b * rate) / rate)) for a, b in want], (bounds, want)
        os.remove(short_path)
        got = json.loads(run("asr", model, "--vad", vad, "--format", "json", *(["--timestamps"] if timed else []), *options, silence).stdout)
        assert got == {"file": silence, "text": "", "stop": "complete", **({"segments": [], "tokens": []} if timed else {})}, got
        print(f"asr --vad and asr --vad -: {counted[0]} and, with a longest region of 2 s, {counted[1]} regions of {len(joined) / 2 / rate:.1f} s, "
              f"the worker's ends of the regions{' with their times' if timed else ''} joined from a file, and each utterance from stdin "
              f"speech_started and speech_stopped at its region's bounds and completed with the worker's text; a region cut within its speech "
              f"and followed by speech too short to keep, padded from stdin as in a file; a file of silence gives an empty text")
        # Fed as fast as it is said, the first of the longest dump's utterances gets deltas before it is committed.
        longest = max(pcms, key=len)
        process = subprocess.Popen([speech, "asr", model, "--vad", vad, "--format", "json", "--rate", str(rate), *options, "-"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(process.stdout))
        reader.start()
        errors = []
        threading.Thread(target=lambda: errors.extend(process.stderr), daemon=True).start()
        while not any(b"reading 16-bit PCM" in line for line in errors):
            assert process.poll() is None, b"".join(errors)
            time.sleep(0.05)
        started = time.perf_counter()
        fed = longest + b"\0" * 4 * rate
        piece = rate // 50 * 2
        for k, at in enumerate(range(0, len(fed), piece)):
            time.sleep(max(0.0, started + k * 0.02 - time.perf_counter()))
            process.stdin.write(fed[at:at + piece])
            process.stdin.flush()
        process.stdin.close()
        reader.join()
        assert process.wait() == 0, b"".join(errors)
        events = [json.loads(line) for line in lines]
        first = events[0]["item_id"]
        kinds = [e["type"].rsplit(".", 1)[1] for e in events if e["item_id"] == first]
        deltas = [e["delta"] for e in events if e["item_id"] == first and e["type"].endswith(".delta")]
        before = kinds[:kinds.index("committed")].count("delta")
        assert before and all(deltas) and kinds[0] == "speech_started" and kinds[-1] == "completed", kinds
        print(f"asr --vad - in real time: {before} deltas of {len(longest) / 2 / rate:.1f} s of speech before its commit, {''.join(deltas)[:30]!r}")
        for command in (["--live"], ["-"], ["--vad", vad, "--live", long], ["--vad", vad, "-", long], ["--vad", vad, "--rate", "8000", long],
                        ["--vad", vad, "--rate", "0", "-"], ["--vad", vad, "--timestamps", "-"], []):
            r = run("asr", model, *command, *options, input=b"", code=2)
            assert "Run speech asr --help" in r.stderr.decode(), (command, r.stderr)
        failure(run("asr", model, "--vad", vad, *options, "-", input=joined[:4001], code=1), "invalid_argument", "audio")
        # The recognition's options are refused before any audio, which no utterance may follow.
        failure(run("asr", model, "--vad", vad, "--language", "zz", *options, "-", input=b"", code=1), "out_of_range", "language")
        # Options that keep more audio uncommitted than the stream holds end it, where no recognition would free any:
        # 27 MiB of silence with a padding of 1000 s.
        r = subprocess.run([speech, "asr", model, "--vad", vad, "--speech-pad-ms", "1000000", "--max-speech-duration-s", "3000", *options, "-"],
                           input=bytes(27 << 20), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        assert r.returncode == 1, (r.returncode, r.stderr[-300:])
        failure(r, "out_of_memory", None)
        # Below 8000 Hz the resampler holds back more audio than the assembly keeps for a region to come.
        failure(run("asr", model, "--vad", vad, "--rate", "100", *options, "-", input=joined[:2 * rate], code=1), "invalid_argument", "audio")
        print("asr --live and - without --vad, with files or --timestamps, --rate without - or of 0, and no audio: exit 2; an odd byte on "
              "stdin and a rate of 100 Hz: exit 1, invalid_argument (audio); a language the model does not take, on stdin "
              "without audio: exit 1, out_of_range (language); 27 MiB of silence kept uncommitted by a padding of 1000 s: exit 1, "
              "out_of_memory")
        run("asr", model, "--vad", model, *options, long, code=2)
        failure(run("asr", model, "--vad", vad, "--threshold", "2", *options, long, code=1), "out_of_range", "threshold")
        failure(run("asr", model, "--threshold", "0.5", *options, long, code=1), "unsupported", "threshold")
        print("asr --vad of a recognition model: exit 2; a threshold above 1 with --vad and a threshold without it: exit 1")
        os.remove(long)
        os.remove(silence)
    r = run("asr", model, "--language", "zz", *options, files[0], code=1)
    failure(r, "out_of_range", "language")
    r = run("asr", model, *options, os.path.join(work, "no-such.wav"), code=1)
    failure(r, "io", "audio")
    print("a language the model does not recognize and a file that is not there: exit 1 with the library's form")
    for path in files:
        os.remove(path)
print("ok")
