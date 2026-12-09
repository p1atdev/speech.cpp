"""Writes src/common/unicode-data.inc: the tables src/common/unicode.cpp normalizes text with, NFC and NFKC, in the
Unicode version of each reference, and those of Python's str.isspace(), str.lower(), str.isdigit() and str.casefold().

usage: uv run python gen_unicode.py ../../src/common/unicode-data.inc

The references run four versions of Unicode, found on 2026-10-06 and 2026-12-08:

- Irodori-TTS's runtime normalizes its text with unicodedata.normalize("NFKC") in Python 3.10 (reference/irodori-tts),
  whose tables are Unicode 13.0.0.
- The Qwen3-TTS and Qwen3-ASR references run Python 3.12, Unicode 15.0.0, whose unicodedata never sees their text: their
  tokenizers are the tokenizers library's (Qwen2TokenizerFast in transformers 4.57.3, Qwen2Tokenizer in 5.18.0), with
  the NFC normalizer that transformers gives them when it builds them from vocab.json and merges.txt.
- Cohere Transcribe's processor times words by labels of unicodedata.normalize("NFKC", word).casefold() in Python 3.12
  (reference/cohere-transcribe), whose tables are Unicode 15.0.0. This script runs a Python 3.12 through uv for them.
- tokenizers 0.22.2 (reference/qwen3-tts) and 0.23.2 (reference/qwen3-asr) both link the unicode-normalization-
  alignments crate 0.1.12, whose tables are Unicode 9.0.0: they give the combining marks that 9.0 added (U+08D4, U+1DFB,
  Adlam, Newa, Bhaiksuki) their classes, and those that 10.0 added (U+1DF6 to U+1DF9, U+0D3B, Zanabazar Square) none.

Each normalization of every code point alone, and every combining class, compared between them: NFC is the same in all
three. Python 3.12 differs from 3.10 in NFKC on 121 code points (U+A7F2 to U+A7F4, 56 of U+10781 to U+107BA, U+1E030 to
U+1E06D) and in the class of 50, all characters that 14.0 and 15.0 added. The crate differs from Python 3.10 in NFD on
U+11938 and in NFKC on 13 code points (U+32FF, U+AB69, U+1F16C, U+1FBF0 to U+1FBF9), characters of 12.0 and 13.0, and in
the class of 58 marks, those of 10.0 to 13.0, which it takes for starters. Texts with them differ in NFC too: U+11935
U+11930 composes to U+11938 in 13.0 and not in the crate, and a mark of 10.0 or later is reordered among the marks
around it in 13.0, where the crate leaves it in place and composes nothing across it. So each normalization keeps the
version of its reference: NFC that of the crate for the Qwen tokenizers, and NFKC that of Python 3.10 for Irodori-TTS.

One set of tables serves all three, because the Unicode Standard keeps the decomposition and the combining class of a
character, and whether it composes, once the character is assigned: the tables of 9.0 are those of 13.0 without the
characters assigned since. This script takes the tables from this Python's unicodedata, 13.0, and finds the entries the
crate lacks by running its normalizers, and those of 15.0 from Python 3.12's, which it checks against the tables of every
version on every code point. Each entry is marked with the first version that has it, 9, 13 or 15:

  kDecompositions     code point, offset and length into kDecompositionPool of its decomposition mapping, one level
                      as UnicodeData.txt gives it, whether the mapping is a compatibility one, and the version; for
                      every code point that has one other than the Hangul syllables, whose decomposition is computed
  kCombiningClasses   ranges of code points with the same non-zero canonical combining class and version
  kCompositions       the pairs that canonical composition joins, what they join into and its version, other than
                      Hangul
  kWhitespace         ranges of the code points str.isspace() accepts, which Python 3.10 and 3.12 accept alike

The table of str.casefold() is Python 3.12's, Unicode 15.0, for Cohere Transcribe:

  kCasefold           code point, offset and length into kCasefoldPool of what str.casefold() makes of it alone, for
                      every code point it changes

The tables of str.lower() and str.isdigit() are this Python's, Unicode 13.0, as the NFC of 13.0 is, for the custom
vocabulary of Haas-ASR (src/families/fastconformer/vocabulary.cpp), which runs on Python 3.11 or later. Python 3.11,
Unicode 14.0, lowers 40 code points otherwise, and takes 167 for cased, 191 for case-ignorable and 10 for digits
otherwise, found on 2026-10-31: all assigned in 14.0 but U+1734, which 14.0 makes a spacing mark, no longer
case-ignorable.

str.lower() replaces each code point with its full lowercase mapping, but for U+03A3, the capital sigma, which CPython's
lower() writes as the final sigma U+03C2 where a cased character comes before it and none after it, skipping
case-ignorable characters on both sides, and as U+03C3 elsewhere. unicodedata gives neither property, so they are read
from what str does: str.title() lowers a letter after a cased character and capitalizes it after any other, and
str.lower() shows which characters the sigma looks past.

  kLowercase          code point, offset and length into kLowercasePool of what str.lower() makes of it alone, for
                      every code point it changes
  kCased              ranges of the code points CPython takes for cased (_PyUnicode_IsCased)
  kCaseIgnorable      ranges of the code points CPython takes for case-ignorable (_PyUnicode_IsCaseIgnorable)
  kDigits             ranges of the code points str.isdigit() accepts
"""

import json
import subprocess
import sys
import unicodedata

from tokenizers import normalizers

assert unicodedata.unidata_version == "13.0.0", unicodedata.unidata_version
HANGUL_FIRST, HANGUL_LAST = 0xAC00, 0xD7A3
VERSIONS = (9, 13, 15)
CRATE = {name: getattr(normalizers, name)() for name in ("NFD", "NFKD", "NFC")}


# What Python 3.12's unicodedata and str.casefold() give, by code point, for the tables of 15.0.
PYTHON_312 = r"""
import json, sys, unicodedata
assert unicodedata.unidata_version == "15.0.0", unicodedata.unidata_version
cps = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
pairs = []
for cp in cps:
    parts = unicodedata.decomposition(chr(cp)).split()
    if len(parts) == 2 and not parts[0].startswith("<"):
        pairs.append([int(parts[0], 16), int(parts[1], 16), cp])
json.dump({
    "decomposition": {cp: unicodedata.decomposition(chr(cp)) for cp in cps if unicodedata.decomposition(chr(cp))},
    "combining": {cp: unicodedata.combining(chr(cp)) for cp in cps if unicodedata.combining(chr(cp))},
    "nfd": {cp: unicodedata.normalize("NFD", chr(cp)) for cp in cps},
    "nfkd": {cp: unicodedata.normalize("NFKD", chr(cp)) for cp in cps},
    "compositions": [p for p in pairs if unicodedata.normalize("NFC", chr(p[0]) + chr(p[1])) == chr(p[2])],
    "casefold": {cp: chr(cp).casefold() for cps in [cps] for cp in cps if chr(cp).casefold() != chr(cp)},
}, sys.stdout)
"""
PY312 = {key: ({int(k): v for k, v in value.items()} if isinstance(value, dict) else value)
         for key, value in json.loads(subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "python", "-I", "-c", PYTHON_312],
                                                     check=True, capture_output=True, text=True).stdout).items()}


def crate(form, texts):
    return [CRATE[form].normalize_str(text) for text in texts]


def ranges(values):
    """(first, last, value) runs of consecutive code points with the same value."""
    out = []
    for cp, value in values:
        if out and out[-1][1] == cp - 1 and out[-1][2] == value:
            out[-1][1] = cp
        else:
            out.append([cp, cp, value])
    return out


code_points = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
crate_nfd = dict(zip(code_points, crate("NFD", [chr(cp) for cp in code_points])))
crate_nfkd = dict(zip(code_points, crate("NFKD", [chr(cp) for cp in code_points])))

mappings = {}
for cp in code_points:
    parts = unicodedata.decomposition(chr(cp)).split()
    if parts and not HANGUL_FIRST <= cp <= HANGUL_LAST:
        compatibility = parts[0].startswith("<")
        since = 9 if crate_nfkd[cp] != chr(cp) else 13
        mappings[cp] = ([int(p, 16) for p in parts[1 if compatibility else 0:]], compatibility, since)

for cp, decomposition in PY312["decomposition"].items():
    parts = decomposition.split()
    compatibility = parts[0].startswith("<")
    mapping = ([int(p, 16) for p in parts[1 if compatibility else 0:]], compatibility)
    if cp in mappings:
        assert mappings[cp][:2] == mapping, hex(cp)
    elif not HANGUL_FIRST <= cp <= HANGUL_LAST:
        mappings[cp] = (*mapping, 15)

classes = {}
for cp in code_points:
    c = unicodedata.combining(chr(cp))
    if c:
        classes[cp] = c
assert all(PY312["combining"][cp] == c for cp, c in classes.items())
# A mark the crate knows is reordered before U+0300 (230) when its class is lower, and after U+0334 (1) when higher. A
# mark with a canonical decomposition is decomposed before its class is read, and its class has its mapping's version.
canonical = {cp for cp, (_, compatibility, _) in mappings.items() if not compatibility}
probes = [cp for cp in classes if cp not in canonical]
texts = ["\u0300" + chr(cp) if classes[cp] < 230 else chr(cp) + "\u0334" for cp in probes]
known = {cp for cp, text, out in zip(probes, texts, crate("NFD", texts)) if out != text}
class_since = {cp: mappings[cp][2] if cp in canonical else 9 if cp in known else 13 for cp in classes}
for cp, c in PY312["combining"].items():
    if cp not in classes:
        classes[cp] = c
        class_since[cp] = 15


def combining(cp, version):
    return classes[cp] if cp in classes and class_since[cp] <= version else 0


def decompose(cp, compatibility, version):
    if HANGUL_FIRST <= cp <= HANGUL_LAST:
        return [ord(c) for c in unicodedata.normalize("NFD", chr(cp))]
    if cp not in mappings or mappings[cp][2] > version or (mappings[cp][1] and not compatibility):
        return [cp]
    return [x for part in mappings[cp][0] for x in decompose(part, compatibility, version)]


def ordered(text, version):
    out = list(text)
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and combining(out[j], version):
            j += 1
        out[i:j] = sorted(out[i:j], key=lambda c: combining(c, version))
        i = max(j, i + 1)
    return "".join(map(chr, out))


for cp in code_points:
    for version, nfd, nfkd in ((15, PY312["nfd"][cp], PY312["nfkd"][cp]),
                               (13, unicodedata.normalize("NFD", chr(cp)), unicodedata.normalize("NFKD", chr(cp))),
                               (9, crate_nfd[cp], crate_nfkd[cp])):
        assert ordered(decompose(cp, False, version), version) == nfd, (hex(cp), version)
        assert ordered(decompose(cp, True, version), version) == nfkd, (hex(cp), version)

compositions = []
for cp, (mapping, compatibility, since) in mappings.items():
    if compatibility or len(mapping) != 2:
        continue
    # Exclusions and non-starter decompositions are the pairs that NFC does not join back.
    if unicodedata.normalize("NFC", chr(mapping[0]) + chr(mapping[1])) == chr(cp):
        compositions.append((mapping[0], mapping[1], cp))
compositions.sort()
joined = crate("NFC", [chr(a) + chr(b) for a, b, _ in compositions])
compositions = [(a, b, cp, 9 if out == chr(cp) else 13) for (a, b, cp), out in zip(compositions, joined)]
known_compositions = {(a, b, cp) for a, b, cp, _ in compositions}
assert known_compositions <= {tuple(c) for c in PY312["compositions"]}
compositions = sorted(compositions + [(a, b, cp, 15) for a, b, cp in PY312["compositions"] if (a, b, cp) not in known_compositions])
assert all(since == mappings[cp][2] for _, _, cp, since in compositions)

decompositions, pool = [], []
for cp in sorted(mappings):
    mapping, compatibility, since = mappings[cp]
    decompositions.append((cp, len(pool), len(mapping), "true" if compatibility else "false", since))
    pool.extend(mapping)
combining_ranges = ranges((cp, (classes[cp], class_since[cp])) for cp in sorted(classes))
whitespace = ranges((cp, 1) for cp in range(0x110000) if chr(cp).isspace())

lowercase, lowercase_pool = [], []
for cp in code_points:
    lower = chr(cp).lower()
    if lower != chr(cp):
        lowercase.append((cp, len(lowercase_pool), len(lower)))
        lowercase_pool.extend(ord(c) for c in lower)
casefold, casefold_pool = [], []
for cp in sorted(PY312["casefold"]):
    folded = PY312["casefold"][cp]
    casefold.append((cp, len(casefold_pool), len(folded)))
    casefold_pool.extend(ord(c) for c in folded)
cased = {cp for cp in code_points if (chr(cp) + "a").title()[-1] == "a"}
# A sigma looks past a case-ignorable character before it, to the cased "A", and stops at any other, which makes it
# final only if it is cased.
ignorable = {cp for cp in code_points
             if ("A" + chr(cp) + "\u03a3").lower()[-1] == "\u03c2" and (chr(cp) + "\u03a3").lower()[-1] != "\u03c2"}
for cp in code_points:
    final = cp in cased and cp not in ignorable
    assert ((chr(cp) + "\u03a3").lower()[-1] == "\u03c2") == final, hex(cp)
    assert (("A\u03a3" + chr(cp)).lower()[1] == "\u03c2") == (cp in ignorable or cp not in cased), hex(cp)
cased_ranges = ranges((cp, 1) for cp in sorted(cased))
ignorable_ranges = ranges((cp, 1) for cp in sorted(ignorable))
digits = ranges((cp, 1) for cp in code_points if chr(cp).isdigit())


def rows(items, per_line, fmt):
    lines = []
    for i in range(0, len(items), per_line):
        lines.append("    " + " ".join(fmt(x) + "," for x in items[i:i + per_line]))
    return "\n".join(lines)


with open(sys.argv[1], "w") as f:
    f.write(f"// Generated by reference/unicode/gen_unicode.py from Unicode {unicodedata.unidata_version}, Python 3.12's 15.0.0 "
            "and the tokenizers library's 9.0.0.\n")
    f.write("static const Decomposition kDecompositions[] = {\n")
    f.write(rows(decompositions, 4, lambda d: "{0x%X, %d, %d, %s, %d}" % d) + "\n};\n")
    f.write("static const uint32_t kDecompositionPool[] = {\n")
    f.write(rows(pool, 10, lambda c: "0x%X" % c) + "\n};\n")
    f.write("static const CombiningClassRange kCombiningClasses[] = {\n")
    f.write(rows(combining_ranges, 4, lambda r: "{0x%X, 0x%X, %d, %d}" % (r[0], r[1], *r[2])) + "\n};\n")
    f.write("static const Composition kCompositions[] = {\n")
    f.write(rows(compositions, 4, lambda c: "{0x%X, 0x%X, 0x%X, %d}" % c) + "\n};\n")
    f.write("static const CodepointRange kWhitespace[] = {\n")
    f.write(rows(whitespace, 4, lambda r: "{0x%X, 0x%X}" % tuple(r[:2])) + "\n};\n")
    f.write("static const CaseMapping kLowercase[] = {\n")
    f.write(rows(lowercase, 4, lambda m: "{0x%X, %d, %d}" % m) + "\n};\n")
    f.write("static const uint32_t kLowercasePool[] = {\n")
    f.write(rows(lowercase_pool, 10, lambda c: "0x%X" % c) + "\n};\n")
    f.write("static const CaseMapping kCasefold[] = {\n")
    f.write(rows(casefold, 4, lambda m: "{0x%X, %d, %d}" % m) + "\n};\n")
    f.write("static const uint32_t kCasefoldPool[] = {\n")
    f.write(rows(casefold_pool, 10, lambda c: "0x%X" % c) + "\n};\n")
    for name, table in (("kCased", cased_ranges), ("kCaseIgnorable", ignorable_ranges), ("kDigits", digits)):
        f.write(f"static const CodepointRange {name}[] = {{\n")
        f.write(rows(table, 4, lambda r: "{0x%X, 0x%X}" % tuple(r[:2])) + "\n};\n")
for version in VERSIONS:
    print(f"{version}: {sum(d[4] <= version for d in decompositions)} decompositions, "
          f"{sum(s <= version for s in class_since.values())} combining classes, "
          f"{sum(c[3] <= version for c in compositions)} compositions")
print(len(pool), "code points of mappings,", len(combining_ranges), "ranges of classes,", len(whitespace), "of whitespace")
print(len(casefold), "casefold mappings,", len(lowercase), "lowercase mappings,", len(cased_ranges), "ranges of cased,", len(ignorable_ranges), "of case-ignorable,",
      len(digits), "of digits")
