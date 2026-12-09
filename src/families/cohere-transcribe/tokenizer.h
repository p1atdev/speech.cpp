#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cohere_transcribe {

/** A text as code points, each with the index of the code point of the original text that it comes from. */
struct TrackedText {
    std::vector<uint32_t> cps;
    std::vector<size_t> origins;
};

/**
 * The bounds of the extended grapheme clusters of `text` as unicode-segmentation 1.13.3 finds them (Unicode 17.0's
 * rules GB3 to GB999): the start of each cluster, then the text's size.
 */
std::vector<size_t> grapheme_bounds(const std::vector<uint32_t> & text);

/**
 * The tokenizers library's Precompiled normalizer, which reads SentencePiece's character map (nmt_nfkc's): the size of
 * a darts-clone trie in bytes, its units, and the strings it maps to, each ending in NUL. A grapheme of fewer than 6
 * bytes of which the trie holds a prefix is replaced whole by the string of its shortest such prefix, which drops the
 * rest of the grapheme; the code points of any other grapheme are each replaced by the string the trie gives the code
 * point, or kept. A replacement's code points come from the first code point it replaces.
 */
class Charsmap {
public:
    /** Reads a character map; one that is malformed throws std::invalid_argument. */
    explicit Charsmap(const std::vector<uint8_t> & bytes);

    TrackedText normalize(const TrackedText & text) const;

private:
    /** The string the trie gives the shortest prefix of `bytes` that it holds, or nullptr where it holds none. */
    const char * transform(const std::string & bytes) const;

    std::vector<uint32_t> trie_;
    std::string strings_;
};

/**
 * The main tokenizer's normalizer: Precompiled, then "▁" before a text that is not empty, then "▁" for each space. The
 * "▁" before the text comes from its first code point.
 */
TrackedText normalize_main(const Charsmap & charsmap, const TrackedText & text);

/**
 * The alignment tokenizer's normalizer: each run of White_Space and U+001C to U+001F as one space; U+066B between two
 * numbers (Nd or No) as "."; each code point of the classes C, P and S removed but ".", and "." removed unless a number
 * comes before and after it; White_Space stripped from both ends; then the main tokenizer's normalizer. The classes are
 * Oniguruma 6.9.10's, Unicode 16.0, with which the tokenizers library matches the normalizer's regular expressions.
 */
std::vector<uint32_t> normalize_alignment(const Charsmap & charsmap, const std::vector<uint32_t> & text);

/**
 * The tokenizers library's BPE model with byte fallback, without a pre-tokenizer: each code point of the text a piece of
 * its own, or its UTF-8 bytes as the pieces <0xHH> where no piece spells it, then, until no merge applies, the merge of
 * the lowest rank among adjacent pieces, the leftmost of equal ranks, joined into the piece that spells both.
 */
class Bpe {
public:
    /** A piece of a text: its id and the code points it spells, [begin, end); a byte piece spells the code point its byte is of. */
    struct Piece {
        int32_t id;
        size_t begin, end;
    };

    /**
     * The pieces `tokens` by id and the merges in rank order, each two pieces joined by a space. A merge of pieces the
     * tokens do not hold, or that join into one they do not hold, or tokens without the 256 byte pieces, throw
     * std::invalid_argument.
     */
    Bpe(std::vector<std::string> tokens, const std::vector<std::string> & merges);

    std::vector<Piece> encode(const std::vector<uint32_t> & text) const;

    const std::string & piece(int32_t id) const { return tokens_[(size_t) id]; }
    /** The id of `piece`, -1 where no token is that piece. */
    int32_t id(const std::string & piece) const;

private:
    std::vector<std::string> tokens_;
    std::unordered_map<std::string, int32_t> ids_;
    /** The rank and the joined piece of each merge, by its two pieces' ids, the left one in the high half. */
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;
    int32_t bytes_[256];
};

/**
 * The added tokens of a tokenizer, found in a text before it is normalized: at each place the leftmost and, of those
 * that start there, the longest. Returns the runs of the text between them as (begin, end, -1) and each added token found
 * as (begin, end, id), in order, in code points.
 */
std::vector<std::pair<std::pair<size_t, size_t>, int32_t>> split_added(const std::vector<uint32_t> & text,
                                                                       const std::vector<std::pair<std::vector<uint32_t>, int32_t>> & added);

/**
 * What the tokenizers' decoder (Replace "▁" by " ", ByteFallback, Fuse, Strip one leading space) makes of one piece, as
 * convert_tokens_to_string([piece]) gives it: a byte piece is its byte where it is ASCII and U+FFFD otherwise.
 */
std::string decode_piece(const std::string & piece);

}  // namespace cohere_transcribe
