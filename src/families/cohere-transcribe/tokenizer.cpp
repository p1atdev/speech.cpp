#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "utf8.h"

namespace cohere_transcribe {

namespace {

/** The categories of unicode-segmentation's grapheme_cat_table, in its order. */
enum class Grapheme : uint8_t {
    Any,
    CR,
    Control,
    Extend,
    Extended_Pictographic,
    InCB_Consonant,
    L,
    LF,
    LV,
    LVT,
    Prepend,
    Regional_Indicator,
    SpacingMark,
    T,
    V,
    ZWJ,
};

struct GraphemeRange {
    uint32_t first, last;
    Grapheme category;
};

struct CodepointRange {
    uint32_t first, last;
};

#include "text-tables.inc"

template <size_t N>
bool in_ranges(const CodepointRange (&ranges)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < ranges[mid].first) hi = mid;
        else if (cp > ranges[mid].last) lo = mid + 1;
        else return true;
    }
    return false;
}

Grapheme category(uint32_t cp) {
    size_t lo = 0, hi = sizeof kGraphemeCategories / sizeof kGraphemeCategories[0];
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < kGraphemeCategories[mid].first) hi = mid;
        else if (cp > kGraphemeCategories[mid].last) lo = mid + 1;
        else return kGraphemeCategories[mid].category;
    }
    return Grapheme::Any;
}

bool incb_linker(uint32_t cp) {
    for (uint32_t linker : kIncbLinkers) {
        if (cp == linker) return true;
    }
    return false;
}

bool control(Grapheme g) { return g == Grapheme::Control || g == Grapheme::CR || g == Grapheme::LF; }

bool number(uint32_t cp) { return in_ranges(kDecimalNumber, cp) || in_ranges(kOtherNumber, cp); }

bool white_space(uint32_t cp) { return in_ranges(kWhiteSpace, cp); }

constexpr uint32_t kWordStart = 0x2581;

// darts-clone's DoubleArrayUnit, as spm_precompiled reads it.
bool has_leaf(uint32_t unit) { return (unit >> 8) & 1; }
uint32_t value(uint32_t unit) { return unit & ((1u << 31) - 1); }
uint32_t label(uint32_t unit) { return unit & ((1u << 31) | 0xFF); }
uint32_t offset(uint32_t unit) { return (unit >> 10) << ((unit & (1u << 9)) >> 6); }

TrackedText tracked(const std::vector<uint32_t> & cps) {
    TrackedText t{cps, std::vector<size_t>(cps.size())};
    for (size_t i = 0; i < cps.size(); i++) t.origins[i] = i;
    return t;
}

}  // namespace

std::vector<size_t> grapheme_bounds(const std::vector<uint32_t> & text) {
    std::vector<size_t> bounds;
    if (text.empty()) return {0};
    bounds.push_back(0);
    Grapheme prev = Grapheme::Any;
    // GB11: whether the text before is Extended_Pictographic Extend*, and whether a ZWJ followed such a run.
    bool pictographic = false, zwj_after_pictographic = false;
    // GB9c: whether the text before is InCB=Consonant [InCB=Extend InCB=Linker]*, and whether a linker is among them.
    bool consonant = false, linker = false;
    // GB12 and GB13: the regional indicators that end the text before.
    size_t indicators = 0;
    for (size_t i = 0; i < text.size(); i++) {
        const uint32_t cp = text[i];
        const Grapheme c = category(cp);
        if (i > 0) {
            bool join;
            if (prev == Grapheme::CR && c == Grapheme::LF) join = true;
            else if (control(prev) || control(c)) join = false;
            else if (prev == Grapheme::L && (c == Grapheme::L || c == Grapheme::V || c == Grapheme::LV || c == Grapheme::LVT)) join = true;
            else if ((prev == Grapheme::LV || prev == Grapheme::V) && (c == Grapheme::V || c == Grapheme::T)) join = true;
            else if ((prev == Grapheme::LVT || prev == Grapheme::T) && c == Grapheme::T) join = true;
            else if (c == Grapheme::Extend || c == Grapheme::ZWJ || c == Grapheme::SpacingMark || prev == Grapheme::Prepend) join = true;
            else if (c == Grapheme::InCB_Consonant && consonant && linker) join = true;
            else if (prev == Grapheme::ZWJ && c == Grapheme::Extended_Pictographic && zwj_after_pictographic) join = true;
            else if (prev == Grapheme::Regional_Indicator && c == Grapheme::Regional_Indicator && indicators % 2 == 1) join = true;
            else join = false;
            if (!join) bounds.push_back(i);
        }
        if (c == Grapheme::ZWJ) {
            zwj_after_pictographic = pictographic;
            pictographic = false;
        } else {
            zwj_after_pictographic = false;
            pictographic = c == Grapheme::Extended_Pictographic || (pictographic && c == Grapheme::Extend);
        }
        if (c == Grapheme::InCB_Consonant) {
            consonant = true;
            linker = false;
        } else if (consonant && incb_linker(cp)) {
            linker = true;
        } else if (!(consonant && in_ranges(kIncbExtend, cp))) {
            consonant = linker = false;
        }
        indicators = c == Grapheme::Regional_Indicator ? indicators + 1 : 0;
        prev = c;
    }
    bounds.push_back(text.size());
    return bounds;
}

Charsmap::Charsmap(const std::vector<uint8_t> & bytes) {
    uint32_t trie_bytes = 0;
    if (bytes.size() >= 4) std::memcpy(&trie_bytes, bytes.data(), 4);
    if (bytes.size() < 4 || trie_bytes % 4 != 0 || trie_bytes == 0 || trie_bytes > bytes.size() - 4) {
        throw std::invalid_argument("its character map is malformed");
    }
    trie_.resize(trie_bytes / 4);
    std::memcpy(trie_.data(), bytes.data() + 4, trie_bytes);
    strings_.assign((const char *) bytes.data() + 4 + trie_bytes, bytes.size() - 4 - trie_bytes);
    if (!decode_utf8(strings_)) throw std::invalid_argument("its character map holds strings that are not UTF-8");
}

const char * Charsmap::transform(const std::string & bytes) const {
    size_t node = offset(trie_[0]);
    for (unsigned char c : bytes) {
        if (c == 0) break;
        node ^= c;
        if (node >= trie_.size() || label(trie_[node]) != c) return nullptr;
        const uint32_t unit = trie_[node];
        node ^= offset(unit);
        if (has_leaf(unit)) {
            if (node >= trie_.size() || value(trie_[node]) >= strings_.size()) return nullptr;
            return strings_.c_str() + value(trie_[node]);
        }
    }
    return nullptr;
}

TrackedText Charsmap::normalize(const TrackedText & text) const {
    TrackedText out;
    const auto put = [&](const char * s, size_t origin) {
        const std::vector<uint32_t> cps = decode_utf8(s).value();
        for (uint32_t cp : cps) {
            out.cps.push_back(cp);
            out.origins.push_back(origin);
        }
    };
    const std::vector<size_t> bounds = grapheme_bounds(text.cps);
    for (size_t g = 0; g + 1 < bounds.size(); g++) {
        const size_t begin = bounds[g], end = bounds[g + 1];
        const std::string grapheme = encode_utf8(std::vector<uint32_t>(text.cps.begin() + (std::ptrdiff_t) begin, text.cps.begin() + (std::ptrdiff_t) end));
        if (grapheme.size() < 6) {
            if (const char * s = transform(grapheme)) {
                put(s, text.origins[begin]);
                continue;
            }
        }
        for (size_t i = begin; i < end; i++) {
            if (const char * s = transform(encode_utf8({text.cps[i]}))) {
                put(s, text.origins[i]);
            } else {
                out.cps.push_back(text.cps[i]);
                out.origins.push_back(text.origins[i]);
            }
        }
    }
    return out;
}

TrackedText normalize_main(const Charsmap & charsmap, const TrackedText & text) {
    TrackedText out = charsmap.normalize(text);
    if (!out.cps.empty()) {
        out.cps.insert(out.cps.begin(), kWordStart);
        out.origins.insert(out.origins.begin(), out.origins.front());
    }
    for (uint32_t & cp : out.cps) {
        if (cp == ' ') cp = kWordStart;
    }
    return out;
}

std::vector<uint32_t> normalize_alignment(const Charsmap & charsmap, const std::vector<uint32_t> & text) {
    std::vector<uint32_t> spaced;
    for (size_t i = 0; i < text.size();) {
        const auto blank = [&](uint32_t cp) { return white_space(cp) || (cp >= 0x1C && cp <= 0x1F); };
        if (!blank(text[i])) {
            spaced.push_back(text[i++]);
            continue;
        }
        while (i < text.size() && blank(text[i])) i++;
        spaced.push_back(' ');
    }
    std::vector<uint32_t> decimal = spaced;
    for (size_t i = 1; i + 1 < spaced.size(); i++) {
        if (spaced[i] == 0x066B && number(spaced[i - 1]) && number(spaced[i + 1])) decimal[i] = '.';
    }
    std::vector<uint32_t> kept;
    for (size_t i = 0; i < decimal.size(); i++) {
        const uint32_t cp = decimal[i];
        bool removed;
        if (cp == '.') {
            removed = i == 0 || i + 1 == decimal.size() || !number(decimal[i - 1]) || !number(decimal[i + 1]);
        } else {
            removed = in_ranges(kOther, cp) || in_ranges(kPunctuation, cp) || in_ranges(kSymbol, cp);
        }
        if (!removed) kept.push_back(cp);
    }
    size_t first = 0, last = kept.size();
    while (first < last && white_space(kept[first])) first++;
    while (last > first && white_space(kept[last - 1])) last--;
    return normalize_main(charsmap, tracked(std::vector<uint32_t>(kept.begin() + (std::ptrdiff_t) first, kept.begin() + (std::ptrdiff_t) last))).cps;
}

Bpe::Bpe(std::vector<std::string> tokens, const std::vector<std::string> & merges) : tokens_(std::move(tokens)) {
    for (size_t i = 0; i < tokens_.size(); i++) {
        if (!tokens_[i].empty()) ids_.emplace(tokens_[i], (int32_t) i);
    }
    for (int b = 0; b < 256; b++) {
        char name[8];
        std::snprintf(name, sizeof name, "<0x%02X>", b);
        bytes_[b] = id(name);
        if (bytes_[b] < 0) throw std::invalid_argument(std::string("its tokens lack the byte piece ") + name);
    }
    for (size_t rank = 0; rank < merges.size(); rank++) {
        const std::string & m = merges[rank];
        const size_t space = m.find(' ');
        if (space == std::string::npos || m.find(' ', space + 1) != std::string::npos) {
            throw std::invalid_argument("its merge \"" + m + "\" is not two pieces joined by a space");
        }
        const std::string left = m.substr(0, space), right = m.substr(space + 1);
        const int32_t a = id(left), b = id(right), joined = id(left + right);
        if (a < 0 || b < 0 || joined < 0) throw std::invalid_argument("its merge \"" + m + "\" joins pieces its tokens do not hold");
        merges_.emplace(((uint64_t) (uint32_t) a << 32) | (uint32_t) b, std::make_pair((int32_t) rank, joined));
    }
}

int32_t Bpe::id(const std::string & piece) const {
    const auto it = ids_.find(piece);
    return it == ids_.end() ? -1 : it->second;
}

std::vector<Bpe::Piece> Bpe::encode(const std::vector<uint32_t> & text) const {
    std::vector<Piece> pieces;
    for (size_t i = 0; i < text.size(); i++) {
        const std::string s = encode_utf8({text[i]});
        const int32_t whole = id(s);
        if (whole >= 0) {
            pieces.push_back({whole, i, i + 1});
        } else {
            for (unsigned char b : s) pieces.push_back({bytes_[b], i, i + 1});
        }
    }
    while (pieces.size() > 1) {
        size_t best = 0;
        int32_t best_rank = -1, joined = -1;
        for (size_t i = 0; i + 1 < pieces.size(); i++) {
            const auto it = merges_.find(((uint64_t) (uint32_t) pieces[i].id << 32) | (uint32_t) pieces[i + 1].id);
            if (it != merges_.end() && (best_rank < 0 || it->second.first < best_rank)) {
                best = i;
                best_rank = it->second.first;
                joined = it->second.second;
            }
        }
        if (best_rank < 0) break;
        pieces[best] = {joined, pieces[best].begin, pieces[best + 1].end};
        pieces.erase(pieces.begin() + (std::ptrdiff_t) best + 1);
    }
    return pieces;
}

std::vector<std::pair<std::pair<size_t, size_t>, int32_t>> split_added(const std::vector<uint32_t> & text,
                                                                       const std::vector<std::pair<std::vector<uint32_t>, int32_t>> & added) {
    std::vector<std::pair<std::pair<size_t, size_t>, int32_t>> out;
    size_t run = 0;
    for (size_t i = 0; i < text.size();) {
        size_t length = 0;
        int32_t id = -1;
        for (const auto & [token, token_id] : added) {
            if (token.size() > length && token.size() <= text.size() - i && std::equal(token.begin(), token.end(), text.begin() + (std::ptrdiff_t) i)) {
                length = token.size();
                id = token_id;
            }
        }
        if (id < 0) {
            i++;
            continue;
        }
        if (run < i) out.push_back({{run, i}, -1});
        out.push_back({{i, i + length}, id});
        i += length;
        run = i;
    }
    if (run < text.size()) out.push_back({{run, text.size()}, -1});
    return out;
}

std::string decode_piece(const std::string & piece) {
    const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
    std::string out;
    if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>' && hex(piece[3]) && hex(piece[4])) {
        const int b = std::stoi(piece.substr(3, 2), nullptr, 16);
        out = b < 0x80 ? std::string(1, (char) b) : encode_utf8({0xFFFD});
    } else {
        const std::string start = encode_utf8({kWordStart});
        for (size_t i = 0; i < piece.size();) {
            if (piece.compare(i, start.size(), start) == 0) {
                out += ' ';
                i += start.size();
            } else {
                out += piece[i++];
            }
        }
    }
    if (!out.empty() && out[0] == ' ') out.erase(0, 1);
    return out;
}

}  // namespace cohere_transcribe
