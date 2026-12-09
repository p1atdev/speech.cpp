"""Writes the cases the C++ text normalization, tag removal, captions, tokenizer and text encoders of v5 are checked
against.

usage: uv run python text_cases.py small <prompts.json> <out dir>

  text-cases.tsv     one line per text: the text's UTF-8 in hex, a tab, the official normalize_text(preserve_tags=True)
                     of it, stripped as resolve_text() and the tokenizer take it, in hex, a tab, and the ids the runtime
                     gives it with <s>
  untagged-cases.tsv one line per normalized text: it in hex, a tab, tag_dropout_text() of it in hex, empty for None,
                     a tab, and its ids, none for None
  join-cases.tsv     one line per continuation: the original text and the text in hex, joined by 1f, a tab,
                     conditioning_text() of them in hex, a tab, and its ids
  caption-cases.tsv  one line per caption: its UTF-8 in hex, a tab, what encode_text_conditions() encodes of it as a
                     voice caption ("Voice: " and the caption as written, or nothing for one that strips to nothing),
                     in hex, a tab, and its ids
  style-cases.tsv    the same for a style caption, after "Style: "
  long-<i>/          for long texts and captions, longer than ModernBERT's local window of 64 tokens on each side, the
                     encoders' outputs as dump.py writes them: input_ids, text_layers and text_state, or caption_ids,
                     caption_layers and caption_state, or style_ids and style_state
  meta.json          in the folder and in each long-<i>/, the model, as dump.py names it

The texts are the prompts' sentences, texts that reach each rule of v5's normalization, the tags it keeps as written
and the markers it protects them with, the byte fallback and the added tokens.
"""

import json
import os
import sys

import numpy as np
import torch
from irodori_tts import inference_runtime as ir
from irodori_tts.request import SamplingRequest, conditioning_text
from irodori_tts.text_normalization import normalize_text, tag_dropout_text

from pins import CODEC, MODELS, model_files, snapshot

name, prompts_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
torch.set_grad_enabled(False)
ir.SilentCipherWatermarker._load_backend = staticmethod(lambda **_: None)
runtime = ir.InferenceRuntime.from_key(ir.RuntimeKey(checkpoint=os.path.join(model_files(name), "model.safetensors"),
                                                     model_device="cpu", codec_repo=os.path.join(snapshot(CODEC), "weights.pth"),
                                                     codec_device="cpu"))
model, tokenizer = runtime.model, runtime.tokenizer
assert runtime.caption_tokenizer is tokenizer
limits = runtime.defaults


def write_meta(folder):
    json.dump({"model": MODELS[name]}, open(os.path.join(folder, "meta.json"), "w", encoding="utf-8"), indent=1)


def ids_of(text):
    return tokenizer.encode(text).tolist() if text else []


def line(given, out):
    return f"{given.encode().hex()}\t{out.encode().hex()}\t{' '.join(map(str, ids_of(out)))}\n"


write_meta(out_dir)
texts = [p["text"] for p in json.load(open(prompts_path, encoding="utf-8"))["prompts"]]
texts += [
    "ＡＳＩＳＴの設定でＶＯＩＣＥＶＯＸの話者を変えたい",
    "ｶﾀｶﾅとﾊﾟﾋﾟﾌﾟﾍﾟﾎﾟ、ｶﾞｷﾞｸﾞ",
    "わ～い〜、それは――違う―。",
    "えーと…………まあ...そうですね..",
    "本当？　すごい！！",
    "タブ\tと[n]改行の印\\[n]",
    "「全体を囲むかぎかっこ」",
    "『二重』",
    "（全角の括弧）",
    "(半角の括弧)",
    "【見出し】",
    "「前」と「後ろ」",
    "「「入れ子」」",
    "「閉じていない",
    "♥と●と◯と〇",
    "①番と②番；セミコロン▼♀♂《》≪≫",
    "ハイフン‐とダッシュ—とマイナス−と─罫線",
    "˗‐‑‒⁃−、―⸺⸻、⎯⏤─━",
    "絵文字😀👍🏽と演出😊😮‍💨🙏",
    "記号★☆※と℃と㍿とⅣとx²とﬁ",
    "数字１２３と４５６、1,234.56円",
    "Ünïcödé café naïve résumé — Ελληνικά Русский 한국어 中文",
    "é combining and ﾞ alone",
    "𠮷野家と🦜",
    "  前後に空白  ",
    "a  b   c",
    "line one\nline two",
    "<s>と<|user|>と</s>",
    "a",
    "あ",
    "…",
    "?!",
    # Tags, kept as written, and text around and inside them.
    "えっと、[laughs] それは本当に<whisper>内緒の話</whisper>なんだけどね。",
    "[soft breathy giggle]ふふ、そうなの？",
    "<slow>ゆっくり</slow>と<fast>はやく</fast>、<emphasis>強く</emphasis>",
    "<soft><whisper>入れ子の</whisper>タグ</soft>",
    "<stress>強勢</stress>と<forceful>力強く</forceful>",
    "[ＡＢＣ　全角のタグ？]と全角の文字ＡＢＣ？",
    "[sigh]",
    "[laughs][sighs]",
    "「[laughs]全体を囲む」",
    "[閉じていないタグ",
    "閉じていない]タグ",
    "<閉じていない山括弧",
    "<unknown>知らないタグ</unknown>",
    "[[二重]]の角括弧",
    "<a<b>>入れ子の山括弧",
    "私用領域の文字と[tag]",
    "[tag]",
    "  [tag]  ",
    "[n]と\\[n]と[tag]",
    "～[tag]～",
]

with open(os.path.join(out_dir, "text-cases.tsv"), "w") as f:
    normalized = []
    for text in texts:
        n = normalize_text(text, preserve_tags=True).strip()
        normalized.append(n)
        f.write(line(text, n))
print(len(texts), "texts")

with open(os.path.join(out_dir, "untagged-cases.tsv"), "w") as f:
    for n in normalized:
        if n:
            f.write(line(n, tag_dropout_text(n) or ""))

joins = [
    ("気象庁によりますと、明日は晴れる見込みです。", "日中の最高気温は二十四度です。"),
    ("「最初の文」", "「次の文」"),
    ("  前の文。  ", "  次の文。  "),
    ("前の文…", "…次の文"),
    ("[laughs]前の文", "<whisper>次の文</whisper>"),
    ("前の文～", "～次の文"),
    ("（前の文", "次の文）"),
]
with open(os.path.join(out_dir, "join-cases.tsv"), "w") as f:
    for original, text in joins:
        request = SamplingRequest(text=text, original_text=original, continuation_latent="unused")
        joined = conditioning_text(request, normalize_text(text, preserve_tags=True))
        f.write(f"{(original + chr(0x1f) + text).encode().hex()}\t{joined.encode().hex()}\t{' '.join(map(str, ids_of(joined)))}\n")

README = "落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。"
captions = [
    README,
    "低く落ち着いた男性の声で、ゆっくりと読み上げてください。",
    "　全角の空白で囲んだ説明　",
    "  half-width spaces around  ",
    "\t\n改行とタブで囲んだ説明\r\n",
    "中に　全角と  半角の空白",
    "一行目\n二行目",
    "A calm female voice, reading softly at a close distance.",
    "ＡＢＣと１２３と12,345.6",
    "楽しそうに😊、ささやくように👂",
    "𠮷野家と🦜と́と",
    "[laughs]と<whisper>",
    "a",
    "　",
    " \t\n　",
    "",
]
LIVELY = "明るく元気な若い女性の声で、はきはきと、少し早口に、語尾を上げて楽しそうに読み上げてください。"
for kind, file, limit in (("voice", "caption-cases.tsv", limits.max_voice_len), ("style", "style-cases.tsv", limits.max_style_len)):
    with open(os.path.join(out_dir, file), "w") as f:
        for caption in captions:
            encoded = kind.title() + ": " + caption if caption.strip() else ""
            f.write(line(caption, encoded))

model_inputs = [
    ("text", "".join(texts[17:20]) + texts[32]),
    ("text", "ログを見たところ、" * 20 + "TypeScriptの型エラーは、<emphasis>tsconfigのstrict</emphasis>を有効にしたことが原因でした。" * 4),
    ("voice", README * 6),
    ("style", LIVELY * 3),
]
for i, (kind, text) in enumerate(model_inputs):
    if kind == "text":
        ids = tokenizer.encode(normalize_text(text, preserve_tags=True).strip())[None]
    else:
        ids = tokenizer.encode(kind.title() + ": " + text)[None]
    n = ids.shape[1]
    assert n > 65, n
    mask = torch.ones(1, n, dtype=torch.bool)
    d = os.path.join(out_dir, f"long-{i}")
    os.makedirs(d, exist_ok=True)
    if kind == "text":
        backbone = model.pretrained_text_backbone
        layers = backbone.backbone(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True, return_dict=True).hidden_states
        state = model.encode_text(ids, mask)[0]
        np.save(os.path.join(d, "input_ids.npy"), ids[0].numpy().astype(np.int32))
        np.save(os.path.join(d, "text_layers.npy"), torch.stack([h[0] for h in layers]).numpy())
        np.save(os.path.join(d, "text_state.npy"), state.numpy())
    else:
        encoder, norm = (model.caption_encoder, model.caption_norm) if kind == "voice" else (model.style_encoder, model.style_norm)
        backbone = model.pretrained_caption_backbone
        state = norm(model._encode_tokens(encoder, backbone, ids, mask))[0]
        np.save(os.path.join(d, ("caption" if kind == "voice" else "style") + "_ids.npy"), ids[0].numpy().astype(np.int32))
        np.save(os.path.join(d, ("caption" if kind == "voice" else "style") + "_state.npy"), state.numpy())
        if kind == "voice":
            layers = backbone.backbone(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True, return_dict=True).hidden_states
            np.save(os.path.join(d, "caption_layers.npy"), torch.stack([h[0] for h in layers]).numpy())
    write_meta(d)
    print(d, kind, n, "tokens")
