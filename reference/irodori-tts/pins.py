"""The pinned weights every script in this folder runs, and the commit of the code pyproject.toml pins."""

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
    "large": {"repository": "Aratako/Irodori-TTS-v4-Large", "revision": "2e0c55428ce97268a507f1feeb2478f8d9148e8b"},
    "mf": {"repository": "Aratako/Irodori-TTS-v4.1-Small-MF", "revision": "ccc78f5d480b6e51b69b2d5042a14c4da04fea6e"},
    "rf": {"repository": "Aratako/Irodori-TTS-v4.1-Small", "revision": "2b28324dc263ed5e6638b3cf3dd94c82ead07b4b"},
}
CODEC = {"repository": "Aratako/Semantic-DACVAE-Japanese-32dim", "revision": "47376ee24834d7a05a48ebabfe3cde29b3c5e214"}


def snapshot(pin):
    """The local folder of a pinned Hugging Face repository, downloaded on first use."""
    return snapshot_download(pin["repository"], revision=pin["revision"])
