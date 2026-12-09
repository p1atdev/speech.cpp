// Checks the words Cohere Transcribe times in a text, and the CTC labels of each, against those of transformers'
// processor on the texts of reference/cohere-transcribe/dump_texts.py: each text's tokens from the main tokenizer, and
// its words with their labels, exactly. It also checks that the words come from the text in order.
//
// usage: cohere-transcribe-text-check <model.gguf> <texts.json>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "args.h"
#include "cohere-transcribe/layout.h"
#include "cohere-transcribe/text.h"
#include "cohere-transcribe/words.h"
#include "json-reader.h"

using namespace cohere_transcribe;

namespace {

std::string labels_of(const std::vector<int32_t> & labels) {
    std::string out;
    for (int32_t l : labels) out += (out.empty() ? "" : " ") + std::to_string(l);
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <texts.json>\n", args[0].c_str());
        return 2;
    }
    try {
        const ModelFile model(args[1], layout);
        const Text text(model);
        const Words words(model);
        std::ifstream in(std::filesystem::u8path(args[2]), std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + args[2]);
        std::stringstream buffer;
        buffer << in.rdbuf();
        const JsonValue cases = parse_json(buffer.str());
        size_t texts = 0, word_count = 0, bad_tokens = 0, bad_words = 0, bad_spans = 0, shown = 0;
        for (const JsonValue & c : cases.items) {
            const std::string & t = c.member("text")->text;
            const JsonValue * language = c.member("language");
            const std::optional<std::string> lang = language->kind == JsonValue::Kind::String ? std::optional<std::string>(language->text) : std::nullopt;
            texts++;
            std::vector<std::string> want_tokens;
            for (const JsonValue & token : c.member("tokens")->items) want_tokens.push_back(token.text);
            if (words.tokens(t) != want_tokens) {
                bad_tokens++;
                if (shown++ < 20) std::printf("TOKENS differ for \"%s\"\n", t.c_str());
            }
            const std::vector<Word> got = words.split(t, text.unspaced(t, lang));
            const std::vector<JsonValue> & want = c.member("words")->items;
            word_count += want.size();
            bool same = got.size() == want.size();
            for (size_t i = 0; same && i < got.size(); i++) {
                std::vector<int32_t> labels;
                for (const JsonValue & l : want[i].items[1].items) labels.push_back(std::stoi(l.text));
                same = got[i].text == want[i].items[0].text && got[i].labels == labels;
                if (!same && shown++ < 20) {
                    std::printf("WORD %zu of \"%s\" (%s): \"%s\" [%s], want \"%s\" [%s]\n", i, t.c_str(), lang ? lang->c_str() : "auto",
                                got[i].text.c_str(), labels_of(got[i].labels).c_str(), want[i].items[0].text.c_str(), labels_of(labels).c_str());
                }
            }
            if (!same) {
                if (got.size() != want.size() && shown++ < 20) {
                    std::printf("WORDS of \"%s\" (%s): %zu, want %zu\n", t.c_str(), lang ? lang->c_str() : "auto", got.size(), want.size());
                }
                bad_words++;
            }
            for (size_t i = 0; i < got.size(); i++) {
                if (got[i].begin > got[i].end || got[i].end > t.size() || (i > 0 && got[i].begin < got[i - 1].begin)) {
                    bad_spans++;
                    break;
                }
            }
        }
        std::printf("%zu texts, %zu words: tokens differ in %zu, words in %zu, spans out of order in %zu\n", texts, word_count, bad_tokens, bad_words,
                    bad_spans);
        return texts > 0 && bad_tokens == 0 && bad_words == 0 && bad_spans == 0 ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
