#pragma once

#include <optional>
#include <string>

namespace irodori {

/** The official normalize_text() a model was trained with, as irodori-tts.text.normalizer names it. */
enum class Normalizer {
    /** v4's: symbol replacements, removal of brackets that enclose the whole text, NFKC, and "..." written as "…". */
    V4,
    /**
     * v5's with preserve_tags: every annotation tag ([...] and <...>) kept as it is written, the rest normalized as v4's
     * but for tabs and U+3000 made spaces, semicolons kept, dashes made "-" or "—" or removed by their kind, and NFKC by
     * Unicode 15.0.
     */
    V5,
};

/** The normalizer the model file `value` of irodori-tts.text.normalizer names. */
Normalizer normalizer_named(const std::string & value);

/** The official runtime's normalization of `text` by `n`, followed by its strip(). */
std::string normalize_text(const std::string & text, Normalizer n);

/**
 * The text a continuation is conditioned on: the normalization of the original text and of the text, joined and then
 * stripped, as the runtime's conditioning_text() makes it.
 */
std::string join_texts(const std::string & original, const std::string & text, Normalizer n);

/**
 * `text` without its annotation tags, as v5's tag_dropout_text() writes it for the guidance's branch without them, or
 * none where it has no tag or nothing but spaces remains.
 */
std::optional<std::string> strip_tags(const std::string & text);

/**
 * What the model encodes of a caption: nothing for one that Python's str.strip() makes empty (the characters Python
 * counts as whitespace, U+3000 among them, removed from both ends), otherwise v4's caption stripped, or v5's as it is
 * written after `prefix` ("Voice: " or "Style: "), as encode_text_conditions() writes it. A caption that is not UTF-8
 * throws, naming `option`.
 */
std::string caption_text(const std::string & caption, Normalizer n, const std::string & prefix, const char * option);

}  // namespace irodori
