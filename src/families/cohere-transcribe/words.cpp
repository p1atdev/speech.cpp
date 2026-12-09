#include "words.h"

#include <stdexcept>

#include "error.h"
#include "unicode.h"
#include "utf8.h"

namespace cohere_transcribe {

namespace {

const std::string p = "cohere-transcribe.";

/** What `make` builds from keys of `m`, where a malformed value throws naming `key`. */
template <typename T, typename Make>
T read(const ModelFile & m, const std::string & key, Make make) {
    try {
        return make();
    } catch (const std::invalid_argument & e) {
        throw Error(Fault::File, m.path() + ": " + key + ": " + e.what() + "; " + m.remedy());
    }
}

/** The texts and ids of the tokens `ids` of `tokens`, which a tokenizer finds in a text before normalizing it. */
std::vector<std::pair<std::vector<uint32_t>, int32_t>> added(const std::vector<std::string> & tokens, const std::vector<int32_t> & ids) {
    std::vector<std::pair<std::vector<uint32_t>, int32_t>> out;
    for (int32_t id : ids) out.push_back({decode_utf8(tokens[(size_t) id]).value(), id});
    return out;
}

TrackedText tracked(const std::vector<uint32_t> & cps, size_t begin, size_t end) {
    TrackedText t;
    for (size_t i = begin; i < end; i++) {
        t.cps.push_back(cps[i]);
        t.origins.push_back(i);
    }
    return t;
}

constexpr uint32_t kWordStart = 0x2581;

}  // namespace

Words::Words(const ModelFile & m)
    : main_(read<Bpe>(m, p + "tokenizer.merges", [&] { return Bpe(m.str_array(p + "tokenizer.tokens"), m.str_array(p + "tokenizer.merges")); })),
      alignment_(read<Bpe>(m, p + "alignment.tokenizer.merges",
                           [&] { return Bpe(m.str_array(p + "alignment.tokenizer.tokens"), m.str_array(p + "alignment.tokenizer.merges")); })),
      main_map_(read<Charsmap>(m, p + "tokenizer.charsmap", [&] { return Charsmap(m.u8_array(p + "tokenizer.charsmap")); })),
      alignment_map_(read<Charsmap>(m, p + "alignment.tokenizer.charsmap", [&] { return Charsmap(m.u8_array(p + "alignment.tokenizer.charsmap")); })),
      main_added_(added(m.str_array(p + "tokenizer.tokens"), m.i32_array(p + "tokenizer.special_ids"))),
      blank_(alignment_.id(encode_utf8({kWordStart}))) {}

std::vector<Bpe::Piece> Words::pieces(const std::vector<uint32_t> & text) const {
    std::vector<Bpe::Piece> out;
    for (const auto & [run, id] : split_added(text, main_added_)) {
        if (id >= 0) {
            out.push_back({id, run.first, run.second});
            continue;
        }
        const TrackedText normalized = normalize_main(main_map_, tracked(text, run.first, run.second));
        for (const Bpe::Piece & piece : main_.encode(normalized.cps)) {
            out.push_back({piece.id, normalized.origins[piece.begin], normalized.origins[piece.end - 1] + 1});
        }
    }
    return out;
}

std::vector<std::string> Words::tokens(const std::string & text) const {
    std::vector<std::string> out;
    for (const Bpe::Piece & piece : pieces(decode_utf8(text).value())) out.push_back(main_.piece(piece.id));
    return out;
}

std::vector<int32_t> Words::labels(const std::string & word) const {
    const std::vector<uint32_t> folded = python_casefold(nfkc(decode_utf8(word).value(), UnicodeVersion::V15));
    std::vector<int32_t> out;
    for (const Bpe::Piece & piece : alignment_.encode(normalize_alignment(alignment_map_, folded))) {
        if (piece.id != blank_) out.push_back(piece.id);
    }
    return out;
}

std::vector<Word> Words::split(const std::string & text, bool unspaced) const {
    const std::vector<uint32_t> cps = decode_utf8(text).value();
    std::vector<size_t> offsets(cps.size() + 1, 0);
    for (size_t i = 0; i < cps.size(); i++) offsets[i + 1] = offsets[i] + encode_utf8({cps[i]}).size();
    std::vector<Word> words;
    const auto add = [&](const std::string & piece, size_t begin, size_t end) {
        const std::string word = decode_piece(piece);
        words.push_back({word, labels(word), offsets[begin], offsets[end]});
    };
    if (unspaced) {
        for (const Bpe::Piece & piece : pieces(cps)) add(main_.piece(piece.id), piece.begin, piece.end);
        return words;
    }
    const TrackedText normalized = normalize_main(main_map_, tracked(cps, 0, cps.size()));
    for (size_t first = 0; first < normalized.cps.size();) {
        size_t last = first + 1;
        while (last < normalized.cps.size() && normalized.cps[last] != kWordStart) last++;
        const std::vector<uint32_t> piece(normalized.cps.begin() + (std::ptrdiff_t) first, normalized.cps.begin() + (std::ptrdiff_t) last);
        add(encode_utf8(piece), normalized.origins[first], normalized.origins[last - 1] + 1);
        first = last;
    }
    return words;
}

}  // namespace cohere_transcribe
