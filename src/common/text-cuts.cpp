#include "text-cuts.h"

#include <algorithm>
#include <iterator>

#include "unicode.h"

namespace {

/** A closing bracket or quotation mark, which stays with the sentence or the clause before it. */
bool closes(uint32_t c) {
    static const uint32_t marks[] = {0x300D, 0x300F, 0xFF09, 0x3011, 0x3015, 0x3009, 0x300B, 0xFF3D, 0xFF5D, 0xFF63,
                                     0x201D, 0x2019, '"', '\'', ')', ']', '}'};
    return std::find(std::begin(marks), std::end(marks), c) != std::end(marks);
}

/** A mark that ends a sentence or a clause wherever it stands: the full-width and half-width forms. */
bool ends_anywhere(uint32_t c, Cut cut) {
    if (cut == Cut::Sentences) return c == 0x3002 || c == 0xFF61 || c == 0xFF01 || c == 0xFF1F || c == 0xFF0E;
    return c == 0x3001 || c == 0xFF64 || c == 0xFF0C || c == 0xFF1B;
}

/** A mark that ends a sentence or a clause where a space or the end follows it, so that 3.14 and 1,000 stay whole. */
bool ends_before_space(uint32_t c, Cut cut) {
    return cut == Cut::Sentences ? c == '.' || c == '!' || c == '?' : c == ',' || c == ';';
}

/** The span from `begin` to `end` without the spaces at either end. */
TextSpan trimmed(const std::string & text, size_t begin, size_t end) {
    while (begin < end) {
        const auto [c, n] = utf8_code_point(text, begin);
        if (!python_space(c)) break;
        begin += n;
    }
    while (end > begin) {
        size_t start = end - 1;
        while (start > begin && ((unsigned char) text[start] >> 6) == 2) start--;
        if (!python_space(utf8_code_point(text, start).first)) break;
        end = start;
    }
    return {begin, end};
}

}  // namespace

std::pair<uint32_t, size_t> utf8_code_point(const std::string & text, size_t at) {
    const auto b = (unsigned char) text[at];
    const size_t n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
    if (n == 0 || at + n > text.size()) return {b, 1};
    uint32_t c = n == 1 ? b : b & (0x7F >> n);
    for (size_t i = 1; i < n; i++) {
        const auto x = (unsigned char) text[at + i];
        if ((x >> 6) != 2) return {b, 1};
        c = (c << 6) | (x & 0x3F);
    }
    return {c, n};
}

std::vector<TextSpan> cut_spans(const std::string & text, Cut cut) {
    std::vector<TextSpan> pieces;
    const auto add = [&](size_t begin, size_t end) {
        const TextSpan piece = trimmed(text, begin, end);
        if (piece.end > piece.begin) pieces.push_back(piece);
    };
    size_t start = 0, at = 0;
    while (at < text.size()) {
        const auto [c, n] = utf8_code_point(text, at);
        size_t end = 0;
        if (cut == Cut::Words) {
            if (python_space(c)) end = at + n;
        } else if (cut == Cut::Sentences && (c == '\n' || c == '\r')) {
            end = at + n;
        } else if (ends_anywhere(c, cut) || ends_before_space(c, cut)) {
            bool anywhere = false;
            size_t after = at;
            while (after < text.size()) {
                const auto [d, m] = utf8_code_point(text, after);
                if (!ends_anywhere(d, cut) && !ends_before_space(d, cut) && !closes(d)) break;
                anywhere |= ends_anywhere(d, cut);
                after += m;
            }
            if (anywhere || after == text.size() || python_space(utf8_code_point(text, after).first)) end = after;
            else at = after;
            if (!end) continue;
        }
        if (end) {
            add(start, end);
            start = at = end;
        } else {
            at += n;
        }
    }
    add(start, text.size());
    return pieces;
}

std::vector<std::string> cut_text(const std::string & text, Cut cut) {
    std::vector<std::string> pieces;
    for (const TextSpan & s : cut_spans(text, cut)) pieces.push_back(text.substr(s.begin, s.end - s.begin));
    return pieces;
}
