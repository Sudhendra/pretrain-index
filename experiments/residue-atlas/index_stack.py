"""Resolve the training stack against the local pretrain-index checkout."""

import json
from pathlib import Path

import yaml

from dataset import digest

ROOT = Path(__file__).resolve().parents[2]
STACK = {
    "protein-language-model-pretraining-esm": "embeddings.encoder, frozen representation",
    "pre-ln-rmsnorm": "model.Residual.norm",
    "swiglu-and-gated-ffns": "model.Residual.forward, local convolutional adaptation",
    "adamw-decoupled": "model.optimizer",
    "cosine-lr-schedule": "model.schedule",
    "fp32-precision-islands-and-wd-masks": "model.optimizer, weight-decay mask and fp32 head",
}


def check(root=ROOT):
    out = {}
    for key, where in STACK.items():
        (path,) = (root / "techniques").glob(f"*/{key}.md")
        entry = yaml.safe_load(path.read_text().split("---", 2)[1])
        if entry["id"] != key:
            raise ValueError(key)
        edges = entry["edges"]
        missing = set(edges.get("requires") or []) - STACK.keys()
        conflicts = set(edges.get("conflicts_with") or []) & STACK.keys()
        if missing or conflicts:
            raise ValueError(f"{key} requires {missing}, conflicts with {conflicts}")
        out[key] = dict(
            file=str(path.relative_to(root)),
            tier=entry["evidence_tier"],
            use=where,
            sha256=digest(path.read_bytes()),
        )
    return out


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
