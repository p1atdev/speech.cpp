#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "model-file.h"
#include "tokenizer.h"

namespace cohere_transcribe {

/** A word that CohereAsrV2Processor times, with the labels of the CTC head that spell it. */
struct Word {
    /** The word as the processor gives it, convert_tokens_to_string() of its token. */
    std::string text;
    /** The CTC head's classes that spell the word, none for a word the head cannot time, such as punctuation. */
    std::vector<int32_t> labels;
    /** The bytes of the text it comes from, [begin, end): from its first code point's place to its last one's end. */
    size_t begin = 0, end = 0;
};

/**
 * The words of a chunk's text, as CohereAsrV2Processor._alignment_targets() makes them. A text written without spaces is
 * split into the main tokenizer's tokens, tokenize(); any other into the words of its normalized text, split before each
 * "▁" as the Metaspace pre-tokenizer splits it. A word's labels are the alignment tokenizer's ids of
 * unicodedata.normalize("NFKC", word).casefold() of Python 3.12, but the blank's. The main tokenizer first splits its
 * text at its added tokens, then normalizes and encodes the runs between them; the alignment tokenizer, which splits its
 * special tokens, encodes the text of one as any other.
 */
class Words {
public:
    explicit Words(const ModelFile & m);

    /** The words of `text`; `unspaced` says that it is written without spaces. */
    std::vector<Word> split(const std::string & text, bool unspaced) const;

    /** The labels of one word. */
    std::vector<int32_t> labels(const std::string & word) const;

    /** The tokens tokenize() gives `text`, for the checks. */
    std::vector<std::string> tokens(const std::string & text) const;

    /** The CTC head's blank, the class of the alignment tokenizer's "▁". */
    int32_t blank() const { return blank_; }

private:
    /** The main tokenizer's pieces of `text`, each with the code points of the text it comes from. */
    std::vector<Bpe::Piece> pieces(const std::vector<uint32_t> & text) const;

    Bpe main_, alignment_;
    Charsmap main_map_, alignment_map_;
    std::vector<std::pair<std::vector<uint32_t>, int32_t>> main_added_;
    int32_t blank_;
};

}  // namespace cohere_transcribe
