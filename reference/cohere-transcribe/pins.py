"""The pinned checkpoints the scripts in this folder read, each weight file checked against its size and SHA-256."""

import hashlib
import os

from huggingface_hub import snapshot_download

MODELS = {
    "cohere-transcribe-2.0": {
        "repository": "CohereLabs/cohere-transcribe-2.0",
        "revision": "48365bd792a8542f8a833ee468c261106a9dc80d",
        "weights": {"model.safetensors": (4294823566, "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30")},
    },
    "cohere-transcribe-2.0-nano": {
        "repository": "CohereLabs/cohere-transcribe-2.0-nano",
        "revision": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
        "weights": {"model.safetensors": (912147414, "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14")},
    },
}


def check(path, size, sha256):
    """Fails unless the file at `path` has the pinned size and SHA-256."""
    actual = os.path.getsize(path)
    if actual != size:
        raise SystemExit(f"{path} has {actual} bytes, not the pinned {size}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"{path} has the SHA-256 {digest.hexdigest()}, not the pinned {sha256}")


def snapshot(pin):
    """
    The local folder of a pinned checkpoint with its configuration, tokenizers, chat template, weights and the FLEURS
    clips of its tests folder, downloaded on first use.
    """
    folder = snapshot_download(pin["repository"], revision=pin["revision"],
                               allow_patterns=["*.json", "*.jinja", "model.safetensors", "alignment_tokenizer/*", "tests/*"])
    for name, (size, sha256) in pin["weights"].items():
        check(os.path.join(folder, name), size, sha256)
    return folder
