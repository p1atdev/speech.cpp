#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

/** Where a text is cut: after its sentences, after its clauses, or at its spaces. */
enum class Cut { Sentences, Clauses, Words };

/** A piece of a text: the bytes from `begin` to `end`, past it. */
struct TextSpan {
    size_t begin = 0, end = 0;
};

/**
 * The pieces of `text` cut after each end of a sentence (。｡！？． always; . ! ? when a space or the end follows;
 * a line break), or after each comma (、､，；, and , ; when a space or the end follows) with the closing marks that
 * follow them, or at each run of spaces, each without the spaces around it; pieces of nothing but spaces are left
 * out.
 */
std::vector<TextSpan> cut_spans(const std::string & text, Cut cut);

/** The text of each of cut_spans(). */
std::vector<std::string> cut_text(const std::string & text, Cut cut);

/** The code point at `at` of `text` and its length in bytes; a byte that begins no valid sequence stands for itself. */
std::pair<uint32_t, size_t> utf8_code_point(const std::string & text, size_t at);
