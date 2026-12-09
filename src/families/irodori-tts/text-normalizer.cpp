#include "text-normalizer.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "error.h"
#include "unicode.h"
#include "utf8.h"

namespace irodori {

namespace {

void replace_all(std::vector<uint32_t> & text, const std::vector<uint32_t> & from, const std::vector<uint32_t> & to) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < text.size();) {
        if (i + from.size() <= text.size() && std::equal(from.begin(), from.end(), text.begin() + i)) {
            out.insert(out.end(), to.begin(), to.end());
            i += from.size();
        } else {
            out.push_back(text[i++]);
        }
    }
    text = std::move(out);
}

std::vector<uint32_t> u32(const char * utf8) { return decode_utf8(utf8).value(); }

/** The UTF-8 of `text` without what Python's str.strip() removes at either end. */
std::string strip(const std::vector<uint32_t> & text) {
    size_t begin = 0, end = text.size();
    while (begin < end && python_space(text[begin])) begin++;
    while (end > begin && python_space(text[end - 1])) end--;
    return encode_utf8(std::vector<uint32_t>(text.begin() + begin, text.begin() + end));
}

/** strip_outer_brackets(): removes a pair of brackets as long as it encloses the whole text. */
void strip_outer_brackets(std::vector<uint32_t> & text) {
    static const std::vector<std::pair<uint32_t, uint32_t>> pairs = {
        {0x300C, 0x300D}, {0x300E, 0x300F}, {0xFF08, 0xFF09}, {0x3010, 0x3011}, {'(', ')'}};
    while (text.size() >= 2) {
        const uint32_t open = text.front(), close = text.back();
        const auto pair = std::find_if(pairs.begin(), pairs.end(), [&](const auto & p) { return p.first == open; });
        if (pair == pairs.end() || pair->second != close) return;
        int depth = 0;
        bool encloses_all = true;
        for (size_t i = 0; i < text.size(); i++) {
            if (text[i] == open) depth++;
            else if (text[i] == close) depth--;
            if (depth == 0 && i + 1 < text.size()) {
                encloses_all = false;
                break;
            }
        }
        if (!encloses_all || depth != 0) return;
        text = std::vector<uint32_t>(text.begin() + 1, text.end() - 1);
    }
}

/** Where the annotation tag that starts at `at` ends, past it: a [ to the first ] with no [ between, or a < to the first > with no < between; 0 for none. */
size_t tag_end(const std::vector<uint32_t> & text, size_t at) {
    const uint32_t open = text[at];
    if (open != '[' && open != '<') return 0;
    const uint32_t close = open == '[' ? ']' : '>';
    for (size_t j = at + 1; j < text.size(); j++) {
        if (text[j] == close) return j + 1;
        if (text[j] == open) return 0;
    }
    return 0;
}

/** Removes every character of `chars` from `text`. */
void remove_all(std::vector<uint32_t> & text, const std::vector<uint32_t> & chars) {
    text.erase(std::remove_if(text.begin(), text.end(), [&](uint32_t c) { return std::find(chars.begin(), chars.end(), c) != chars.end(); }),
               text.end());
}

/** A run of three or more ellipses becomes two. */
void shorten_ellipses(std::vector<uint32_t> & text) {
    std::vector<uint32_t> runs;
    for (size_t i = 0; i < text.size();) {
        size_t j = i;
        while (j < text.size() && text[j] == 0x2026) j++;
        if (j - i >= 3) {
            runs.push_back(0x2026);
            runs.push_back(0x2026);
            i = j;
        } else if (j > i) {
            runs.insert(runs.end(), text.begin() + i, text.begin() + j);
            i = j;
        } else {
            runs.push_back(text[i++]);
        }
    }
    text = std::move(runs);
}

/** v4's normalize_text(), before the runtime's strip(). */
std::vector<uint32_t> normalized_v4(std::vector<uint32_t> text) {
    static const std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> simple = {
        {u32("\t"), {}}, {u32("[n]"), {}}, {u32("\\[n\\]"), {}}, {u32("　"), {}}, {u32("？"), u32("?")},
        {u32("！"), u32("!")}, {u32("♥"), u32("♡")}, {u32("●"), u32("○")}, {u32("◯"), u32("○")},
        {u32("〇"), u32("○")}};
    for (const auto & [from, to] : simple) replace_all(text, from, to);

    static const std::vector<uint32_t> removed = u32(";▼♀♂《》≪≫①②③④⑤⑥");
    auto is_dash = [](uint32_t c) {
        return c == 0x02D7 || (c >= 0x2010 && c <= 0x2015) || c == 0x2043 || c == 0x2212 || c == 0x23AF ||
               c == 0x23E4 || c == 0x2500 || c == 0x2501 || c == 0x2E3A || c == 0x2E3B;
    };
    text.erase(std::remove_if(text.begin(), text.end(), [&](uint32_t c) {
                   return std::find(removed.begin(), removed.end(), c) != removed.end() || is_dash(c);
               }),
               text.end());
    for (uint32_t & c : text) {
        if (c == 0xFF5E || c == 0x301C) c = 0x30FC;
    }
    shorten_ellipses(text);
    strip_outer_brackets(text);
    text = nfkc(text, UnicodeVersion::V13);
    replace_all(text, u32("..."), {0x2026});
    replace_all(text, u32(".."), {0x2026});
    return text;
}

/**
 * v5's normalize_text(preserve_tags=True), before the runtime's strip(). Each tag is set aside behind a marker, the
 * first private-use character from U+E000 that the text lacks, its index and the marker again, and put back last, as
 * the official code does, so that the rules act on the text around the tags alone.
 */
std::vector<uint32_t> normalized_v5(std::vector<uint32_t> text) {
    uint32_t marker = 0xE000;
    while (std::find(text.begin(), text.end(), marker) != text.end()) marker++;
    std::vector<std::vector<uint32_t>> tags;
    std::vector<uint32_t> marked;
    for (size_t i = 0; i < text.size();) {
        const size_t end = tag_end(text, i);
        if (end == 0) {
            marked.push_back(text[i++]);
            continue;
        }
        tags.emplace_back(text.begin() + i, text.begin() + end);
        const std::vector<uint32_t> index = u32(std::to_string(tags.size() - 1).c_str());
        marked.push_back(marker);
        marked.insert(marked.end(), index.begin(), index.end());
        marked.push_back(marker);
        i = end;
    }
    text = std::move(marked);

    static const std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> simple = {
        {u32("\t"), u32(" ")}, {u32("\\[n\\]"), {}}, {u32("[n]"), {}}, {u32("　"), u32(" ")}, {u32("？"), u32("?")},
        {u32("！"), u32("!")}, {u32("♥"), u32("♡")}, {u32("●"), u32("○")}, {u32("◯"), u32("○")}, {u32("〇"), u32("○")}};
    for (const auto & [from, to] : simple) replace_all(text, from, to);
    remove_all(text, u32("▼♀♂《》≪≫①②③④⑤⑥"));
    for (uint32_t & c : text) {
        if (c == 0x02D7 || (c >= 0x2010 && c <= 0x2012) || c == 0x2043 || c == 0x2212) c = '-';
        else if (c == 0x2015 || c == 0x2E3A || c == 0x2E3B) c = 0x2014;
    }
    remove_all(text, {0x23AF, 0x23E4, 0x2500, 0x2501});
    for (uint32_t & c : text) {
        if (c == 0xFF5E || c == 0x301C) c = 0x30FC;
    }
    shorten_ellipses(text);
    strip_outer_brackets(text);
    text = nfkc(text, UnicodeVersion::V15);
    replace_all(text, u32("..."), {0x2026});
    replace_all(text, u32(".."), {0x2026});

    for (size_t k = 0; k < tags.size(); k++) {
        std::vector<uint32_t> key = {marker};
        const std::vector<uint32_t> index = u32(std::to_string(k).c_str());
        key.insert(key.end(), index.begin(), index.end());
        key.push_back(marker);
        replace_all(text, key, tags[k]);
    }
    return text;
}

std::vector<uint32_t> decoded(const std::string & raw, const char * option) {
    std::optional<std::vector<uint32_t>> d = decode_utf8(raw);
    if (!d) throw Error(Fault::InvalidArgument, std::string("the ") + option + " is not valid UTF-8", option);
    return std::move(*d);
}

std::vector<uint32_t> normalized(const std::string & raw, Normalizer n, const char * option) {
    std::vector<uint32_t> text = decoded(raw, option);
    return n == Normalizer::V4 ? normalized_v4(std::move(text)) : normalized_v5(std::move(text));
}

}  // namespace

Normalizer normalizer_named(const std::string & value) { return value == "v5" ? Normalizer::V5 : Normalizer::V4; }

std::string normalize_text(const std::string & raw, Normalizer n) { return strip(normalized(raw, n, "text")); }

std::string join_texts(const std::string & original, const std::string & text, Normalizer n) {
    std::vector<uint32_t> joined = normalized(original, n, "original_text");
    const std::vector<uint32_t> rest = normalized(text, n, "text");
    joined.insert(joined.end(), rest.begin(), rest.end());
    return strip(joined);
}

std::optional<std::string> strip_tags(const std::string & raw) {
    const std::vector<uint32_t> text = decoded(raw, "text");
    std::vector<uint32_t> out;
    for (size_t i = 0; i < text.size();) {
        const size_t end = tag_end(text, i);
        if (end == 0) out.push_back(text[i++]);
        else i = end;
    }
    if (out.size() == text.size() || strip(out).empty()) return std::nullopt;
    return encode_utf8(out);
}

std::string caption_text(const std::string & caption, Normalizer n, const std::string & prefix, const char * option) {
    const std::string stripped = strip(decoded(caption, option));
    if (stripped.empty()) return "";
    return n == Normalizer::V4 ? stripped : prefix + caption;
}

}  // namespace irodori
