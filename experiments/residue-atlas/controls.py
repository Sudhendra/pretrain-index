"""Fixed reference rankings. Metapredict targets disorder, a proxy for this task."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import DATA, read_jsonl
from embeddings import cache_path

META = DATA / "metapredict-3.1.1-V3"


def metapredict(rows):
    import metapredict as meta

    todo = [
        r["seq"]
        for r in rows
        if r["split"] != "train" and not cache_path(r["seq"], META).exists()
    ]
    META.mkdir(exist_ok=True, parents=True)
    if todo:
        pairs = meta.predict_disorder(
            todo,
            version="V3",
            device="cpu",
            round_values=False,
            batch_size=32,
            show_progress_bar=False,
        )
        for seq, (returned, scores) in zip(todo, pairs, strict=True):
            if (
                returned != seq
                or len(scores) != len(seq)
                or not np.isfinite(scores).all()
            ):
                raise ValueError("invalid metapredict output")
            np.save(cache_path(seq, META), scores)


def end_score(seq):
    d = np.arange(len(seq))
    return 1 / (1 + np.minimum(d, d[::-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DATA / "cohort.jsonl")
    args = parser.parse_args()
    torch.set_num_threads(2)
    metapredict(read_jsonl(args.input))
