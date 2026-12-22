"""Score a single protein with the released three-seed hybrid, using no structure information."""

import argparse
import csv
import json
from blend import combine
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from dataset import AA
from embeddings import REVISION, embed, encoder
from model import Head, features
from train import SEEDS


@torch.inference_mode()
def score(seq, array, weights, variant="hybrid"):
    x = torch.from_numpy(array).float()
    if len(seq) != len(x):
        raise ValueError("one embedding per residue is required")
    local = features(seq)[None]
    mask = torch.ones((1, len(seq)), dtype=torch.bool)
    predictions = []
    for seed in SEEDS:
        with safe_open(
            weights / f"{variant}-{seed}.safetensors", framework="pt"
        ) as checkpoint:
            if (
                checkpoint.metadata()["variant"] != variant
                or checkpoint.metadata()["encoder"] != REVISION
            ):
                raise ValueError("incompatible checkpoint")
            state = {k: checkpoint.get_tensor(k) for k in checkpoint.keys()}
        normalized = (x - state.pop("mean")) / state.pop("std")
        head = Head(variant, x.shape[1]).eval()
        head.load_state_dict(state)
        predictions.append(head(normalized[None], local, mask)[0].sigmoid())
    return torch.stack(predictions).mean(0).numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "sequence", help="One unwrapped amino-acid sequence without a FASTA header"
    )
    p.add_argument("--weights", type=Path, default=Path("results"))
    p.add_argument(
        "--blend",
        action="store_true",
        help="use the exploratory mixture selected on validation",
    )
    args = p.parse_args()
    seq = args.sequence.upper()
    if not 70 <= len(seq) <= 400 or set(seq) - set(AA):
        p.error("expected 70–400 standard amino acids")
    torch.set_num_threads(2)
    x = embed([seq], *encoder(), "cpu")[0]
    output = score(seq, x, args.weights)
    if args.blend:
        cfg = json.loads((args.weights / "metrics.json").read_text())["exploratory"][
            "blend"
        ]
        output = combine(
            score(seq, x, args.weights, "linear"),
            output,
            cfg["hybrid_weight"],
            cfg["window"],
        )
    writer = csv.writer(sys.stdout)
    writer.writerow(("position", "residue", "missing_ca_score"))
    for i, (aa, s) in enumerate(zip(seq, output, strict=True), 1):
        writer.writerow((i, aa, f"{s:.6f}"))
