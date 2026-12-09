"""Dumps the words CohereAsrV2Processor times in each of a list of texts, with their labels, for the check of the text.

usage: uv run python dump_texts.py <texts.jsonl> <out.json>

Each line of texts.jsonl is {"text": ..., "language": a language code or null}, a transcript as decode() gives one, in
the language the request forced or null for one it left to the model. Writes out.json, a list with, for each text, its
language, the main tokenizer's normalized text (normalizer.normalize_str()), its tokens (tokenize()), and the words of
_alignment_targets(), each with its CTC labels, as align_word_timestamps() times them. Both models have the same
tokenizers, which the script checks.
"""

import json
import sys

from transformers import AutoProcessor

from pins import MODELS, snapshot

processors = [AutoProcessor.from_pretrained(snapshot(pin)) for pin in MODELS.values()]
processor = processors[0]
for other in processors[1:]:
    assert other.tokenizer.backend_tokenizer.to_str() == processor.tokenizer.backend_tokenizer.to_str()
    assert other.alignment_tokenizer.backend_tokenizer.to_str() == processor.alignment_tokenizer.backend_tokenizer.to_str()

out = []
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        text, language = item["text"], item["language"]
        words, _, _ = processor._alignment_targets(text, language)
        out.append({"text": text, "language": language,
                    "normalized": processor.tokenizer.backend_tokenizer.normalizer.normalize_str(text),
                    "tokens": processor.tokenizer.tokenize(text),
                    "words": [[word, labels] for word, labels in words]})
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print(len(out), "texts,", sum(len(t["words"]) for t in out), "words")
