"""Writes src/families/cohere-transcribe/text-tables.inc: the Unicode tables with which the tokenizers library reads
Cohere Transcribe's text, taken from the sources of the crates that tokenizers 0.23.3 links.

usage: uv run python gen_text_tables.py ../../src/families/cohere-transcribe/text-tables.inc

The `Precompiled` normalizer splits a text into extended grapheme clusters by unicode-segmentation 1.13.3, whose
tables are Unicode 17.0.0; the alignment tokenizer's `Replace` normalizers match regular expressions with Oniguruma
6.9.10 (onig_sys 69.9.3), whose classes are Unicode 16.0.0. The versions are those of tokenizers 0.23.3's
bindings/python/Cargo.lock, and each crate is fetched from crates.io and checked against the SHA-256 the lock file
gives. The tables:

  kGraphemeCategories  ranges of code points with their Grapheme_Cluster_Break, as the crate's grapheme_cat_table
                       gives them: Extended_Pictographic and InCB=Consonant are categories of their own, and a code
                       point outside every range is Any
  kIncbExtend          ranges of the code points of InCB=Extend
  kIncbLinkers         the code points of InCB=Linker
  kWhiteSpace          Oniguruma's \\s, White_Space
  kOther, kPunctuation, kSymbol, kDecimalNumber, kOtherNumber
                       Oniguruma's \\p{C} (unassigned code points included), \\p{P}, \\p{S}, \\p{Nd} and \\p{No}
"""

import hashlib
import io
import re
import sys
import tarfile
import urllib.request

CRATES = {
    "unicode-segmentation": ("1.13.3", "c6f5d3c3b1bf09027a88a6bc961fc00497d651009560b5463668dc81b0fa87a8"),
    "onig_sys": ("69.9.3", "1e68317604e77e53b85896388e1a803c1d21b74c899ec9e5e1112db90735edd7"),
}
CATEGORIES = ["Any", "CR", "Control", "Extend", "Extended_Pictographic", "InCB_Consonant", "L", "LF", "LV", "LVT",
              "Prepend", "Regional_Indicator", "SpacingMark", "T", "V", "ZWJ"]


def crate(name):
    """The files of a crate's source, by their path in the archive."""
    version, sha256 = CRATES[name]
    with urllib.request.urlopen(f"https://static.crates.io/crates/{name}/{name}-{version}.crate") as response:
        data = response.read()
    assert hashlib.sha256(data).hexdigest() == sha256, f"{name} {version} is not the crate tokenizers 0.23.3 locks"
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                files[member.name.split("/", 1)[1]] = archive.extractfile(member).read().decode("utf-8", errors="replace")
    return files


def rust_table(source, name):
    """The body of the Rust array `name`."""
    start = source.index(f"const {name}: &[")
    return source[start:source.index("];", start)]


def char(text):
    return int(text, 16)


segmentation = crate("unicode-segmentation")["src/tables.rs"]
assert "pub const UNICODE_VERSION: (u64, u64, u64) = (17, 0, 0);" in segmentation
categories = [(char(a), char(b), CATEGORIES.index(c[3:]))
              for a, b, c in re.findall(r"\('\\u\{([0-9a-fA-F]+)\}',\s*'\\u\{([0-9a-fA-F]+)\}',\s*(GC_\w+)\)",
                                        rust_table(segmentation, "grapheme_cat_table"))]
assert len(categories) == rust_table(segmentation, "grapheme_cat_table").count("GC_")
assert all(categories[i][1] < categories[i + 1][0] for i in range(len(categories) - 1))
incb_extend = [(char(a), char(b)) for a, b in re.findall(r"\('\\u\{([0-9a-fA-F]+)\}',\s*'\\u\{([0-9a-fA-F]+)\}'\)",
                                                          rust_table(segmentation, "InCB_Extend_table"))]
assert len(incb_extend) == rust_table(segmentation, "InCB_Extend_table").count("('")
linker_body = segmentation[segmentation.index("pub fn is_incb_linker"):]
linkers = [char(c) for c in re.findall(r"'\\u\{([0-9a-fA-F]+)\}'", linker_body[:linker_body.index("\n}")])]

onig = crate("onig_sys")
version = onig["oniguruma/src/oniguruma.h"]
assert all(f"#define ONIGURUMA_VERSION_{part}" in version for part in ("MAJOR   6", "MINOR   9", "TEENY   10"))
properties = onig["oniguruma/src/unicode_property_data.c"]
assert "#define UNICODE_PROPERTY_VERSION  160000" in properties


def onig_class(name):
    """The ranges of Oniguruma's CR_<name>, its first number being their count."""
    start = properties.index(f"\nCR_{name}[] = {{")
    numbers = [int(x, 16) if x.startswith("0x") else int(x)
               for x in re.findall(r"0x[0-9a-f]+|\d+", properties[start + len(f"\nCR_{name}[] = {{"):properties.index("};", start)])]
    count, values = numbers[0], numbers[1:]
    assert len(values) == 2 * count
    return list(zip(values[0::2], values[1::2]))


classes = {"kWhiteSpace": onig_class("Space"), "kOther": onig_class("C"), "kPunctuation": onig_class("P"),
           "kSymbol": onig_class("S"), "kDecimalNumber": onig_class("Digit"), "kOtherNumber": onig_class("No")}
assert "#define CR_Nd CR_Digit" in properties and "#define CR_White_Space CR_Space" in properties


def rows(items, per_line, fmt):
    return "\n".join("    " + " ".join(fmt(x) + "," for x in items[i:i + per_line]) for i in range(0, len(items), per_line))


with open(sys.argv[1], "w") as f:
    f.write("// Generated by reference/cohere-transcribe/gen_text_tables.py from unicode-segmentation 1.13.3 (Unicode 17.0.0) "
            "and onig_sys 69.9.3 (Oniguruma 6.9.10, Unicode 16.0.0).\n")
    f.write("static const GraphemeRange kGraphemeCategories[] = {\n")
    f.write(rows(categories, 4, lambda r: "{0x%X, 0x%X, Grapheme::%s}" % (r[0], r[1], CATEGORIES[r[2]])) + "\n};\n")
    f.write("static const CodepointRange kIncbExtend[] = {\n")
    f.write(rows(incb_extend, 6, lambda r: "{0x%X, 0x%X}" % r) + "\n};\n")
    f.write("static const uint32_t kIncbLinkers[] = {\n")
    f.write(rows(linkers, 10, lambda c: "0x%X" % c) + "\n};\n")
    for name, ranges in classes.items():
        f.write(f"static const CodepointRange {name}[] = {{\n")
        f.write(rows(ranges, 6, lambda r: "{0x%X, 0x%X}" % r) + "\n};\n")
print(len(categories), "grapheme ranges,", len(incb_extend), "InCB=Extend ranges,", len(linkers), "linkers;",
      ", ".join(f"{name} {len(ranges)}" for name, ranges in classes.items()))
