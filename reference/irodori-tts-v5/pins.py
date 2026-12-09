"""The pinned weights every script in this folder runs, and the commit of the code pyproject.toml pins. The official
code of v5 reads no checkpoint of v4, so v5 has this folder of its own beside reference/irodori-tts/."""

import importlib.metadata
import json

from huggingface_hub import snapshot_download

try:
    _direct_url = importlib.metadata.distribution("irodori-tts").read_text("direct_url.json")
    _installed = json.loads(_direct_url) if _direct_url else None
except importlib.metadata.PackageNotFoundError:
    _installed = None

CODE = (
    {"repository": _installed["url"], "commit": _installed["vcs_info"]["commit_id"]}
    if _installed and "vcs_info" in _installed
    else {"repository": "local", "commit": "local"}
)
MODELS = {
    "small": {"repository": "Aratako/Irodori-TTS-v5-Small", "revision": "c3d7e80b0a139367c55c366b1b66106fed10ba06"},
}
CODEC = {"repository": "Aratako/Semantic-DACVAE-Japanese-32dim", "revision": "47376ee24834d7a05a48ebabfe3cde29b3c5e214"}


def snapshot(pin, patterns=None):
    """The local folder of a pinned Hugging Face repository, downloaded on first use: the files that match patterns, or
    all of them."""
    return snapshot_download(pin["repository"], revision=pin["revision"], allow_patterns=patterns)


def model_files(name):
    """The folder of a pinned model with its weights, tokenizer and card, without its sample audio."""
    return snapshot(MODELS[name], ["model.safetensors", "tokenizer/*", "README.md"])
