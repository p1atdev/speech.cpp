#include "text.h"

#include <algorithm>

#include "unicode.h"
#include "utf8.h"

namespace cohere_transcribe {

namespace {

/** The byte a piece "<0xNN>" stands for, under the tokenizer's byte fallback, or none for another piece. */
std::optional<uint8_t> byte_piece(const std::string & piece) {
    if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>') return std::nullopt;
    const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    const int high = hex(piece[3]), low = hex(piece[4]);
    if (high < 0 || low < 0) return std::nullopt;
    return (uint8_t) (high * 16 + low);
}

/** Python's str.strip() of UTF-8 text: the whitespace that str.isspace() names, at either end. */
std::string python_strip(const std::string & text) {
    const std::vector<uint32_t> cps = decode_utf8(text).value_or(std::vector<uint32_t>{});
    size_t first = 0, last = cps.size();
    while (first < last && python_space(cps[first])) first++;
    while (last > first && python_space(cps[last - 1])) last--;
    return encode_utf8(std::vector<uint32_t>(cps.begin() + (std::ptrdiff_t) first, cps.begin() + (std::ptrdiff_t) last));
}

/** Python's str.rstrip(). */
std::string python_rstrip(const std::string & text) {
    std::vector<uint32_t> cps = decode_utf8(text).value_or(std::vector<uint32_t>{});
    while (!cps.empty() && python_space(cps.back())) cps.pop_back();
    return encode_utf8(cps);
}

}  // namespace

Text::Text(const ModelFile & m)
    : tokens_(m.str_array("cohere-transcribe.tokenizer.tokens")),
      special_(tokens_.size(), false),
      unspaced_languages_(m.str_array("cohere-transcribe.output.unspaced_languages")) {
    for (int32_t id : m.i32_array("cohere-transcribe.tokenizer.special_ids")) special_[(size_t) id] = true;
    const std::vector<int32_t> ranges = m.i32_array("cohere-transcribe.output.unspaced_ranges");
    for (size_t i = 0; i + 1 < ranges.size(); i += 2) unspaced_ranges_.push_back({(uint32_t) ranges[i], (uint32_t) ranges[i + 1]});
}

std::string Text::decode(const std::vector<int32_t> & ids) const {
    // The tokenizer's decoders in turn: Replace "▁" with " ", ByteFallback, Fuse, then Strip one leading space.
    std::string text;
    std::string bytes;
    size_t byte_pieces = 0;
    const auto flush = [&] {
        if (bytes.empty()) return;
        // ByteFallback writes the bytes of a run of byte pieces where they are UTF-8, and U+FFFD for each piece where not.
        if (decode_utf8(bytes)) {
            text += bytes;
        } else {
            for (size_t i = 0; i < byte_pieces; i++) text += "\xEF\xBF\xBD";
        }
        bytes.clear();
        byte_pieces = 0;
    };
    for (int32_t id : ids) {
        if (id < 0 || (size_t) id >= tokens_.size() || special_[(size_t) id]) continue;
        const std::string & piece = tokens_[(size_t) id];
        if (const std::optional<uint8_t> b = byte_piece(piece)) {
            bytes.push_back((char) *b);
            byte_pieces++;
            continue;
        }
        flush();
        for (size_t i = 0; i < piece.size();) {
            if (piece.compare(i, 3, "\xE2\x96\x81") == 0) {
                text += ' ';
                i += 3;
            } else {
                text += piece[i++];
            }
        }
    }
    flush();
    if (!text.empty() && text[0] == ' ') text.erase(0, 1);
    return python_strip(text);
}

bool Text::unspaced(const std::string & text, const std::optional<std::string> & language) const {
    if (language) return std::find(unspaced_languages_.begin(), unspaced_languages_.end(), *language) != unspaced_languages_.end();
    size_t letters = 0, unspaced = 0;
    for (uint32_t cp : decode_utf8(text).value_or(std::vector<uint32_t>{})) {
        if (!unicode_letter(cp)) continue;
        letters++;
        if (std::any_of(unspaced_ranges_.begin(), unspaced_ranges_.end(), [&](const auto & r) { return cp >= r.first && cp <= r.second; })) {
            unspaced++;
        }
    }
    return 2 * unspaced > letters;
}

std::string Text::join(const std::vector<std::string> & texts, const std::optional<std::string> & language, std::vector<size_t> * starts) const {
    if (starts) starts->assign(texts.size(), 0);
    if (texts.size() == 1) return texts[0];
    // _reassemble_chunk_texts(): the texts that are not blank, the first stripped on the right and the others on both sides.
    std::vector<std::string> parts;
    std::vector<size_t> owners, stripped;
    for (size_t k = 0; k < texts.size(); k++) {
        const std::string & t = texts[k];
        if (python_strip(t).empty()) continue;
        parts.push_back(parts.empty() ? python_rstrip(t) : python_strip(t));
        owners.push_back(k);
        stripped.push_back(parts.size() == 1 ? 0 : python_rstrip(t).size() - parts.back().size());
    }
    const auto joined = [&](const std::string & separator) {
        std::string out;
        for (size_t i = 0; i < parts.size(); i++) {
            out += i ? separator : "";
            if (starts) (*starts)[owners[i]] = out.size() - stripped[i];
            out += parts[i];
        }
        return out;
    };
    const std::string together = joined("");
    return unspaced(together, language) ? together : joined(" ");
}

}  // namespace cohere_transcribe
