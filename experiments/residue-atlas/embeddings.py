"""Sequence-only adapter for a pinned ESM-2 checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import DATA, digest, fetch, read_jsonl

REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
MODEL = "facebook/esm2_t6_8M_UR50D"
HASHES = {
    "config.json": "facb9355e8252149f6f99dff5fd1e32e890c3c655362b261d0c81cd6b5839c85",
    "model.safetensors": "24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189",
    "vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
    "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    "tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
}


def encoder():
    from transformers import EsmModel, EsmTokenizer

    path = DATA / "esm"
    for name, sha in HASHES.items():
        fetch(
            f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
            path / name,
            sha,
        )
    tokenizer = EsmTokenizer.from_pretrained(path, local_files_only=True)
    model = EsmModel.from_pretrained(
        path, add_pooling_layer=False, local_files_only=True, use_safetensors=True
    ).eval()
    return tokenizer, model


def cache_path(seq, directory):
    return directory / (digest(seq.encode()) + ".npy")


@torch.inference_mode()
def embed(seqs, tokenizer, model, device):
    encoded = tokenizer(seqs, padding=True, return_tensors="pt").to(device)
    if encoded["attention_mask"].sum(dim=1).tolist() != [len(s) + 2 for s in seqs]:
        raise ValueError("token alignment error")
    emb = model(**encoded).last_hidden_state.cpu().numpy()
    return [emb[i, 1 : 1 + len(s)].astype(np.float16) for i, s in enumerate(seqs)]


def populate(rows, device):
    directory = DATA / REVISION
    directory.mkdir(exist_ok=True)
    todo = sorted(
        {r["seq"] for r in rows if not cache_path(r["seq"], directory).exists()},
        key=lambda s: (len(s), s),
    )
    if not todo:
        return
    tokenizer, model = encoder()
    model.to(device)
    for i in range(0, len(todo), 8):
        seqs = todo[i : i + 8]
        for seq, x in zip(seqs, embed(seqs, tokenizer, model, device), strict=True):
            tmp = cache_path(seq, directory).with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f, x)
            tmp.replace(cache_path(seq, directory))
        if i % 80 == 0:
            print(f"embedded {i + len(seqs)} of {len(todo)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", type=Path, default=DATA / "cohort.jsonl")
    args = parser.parse_args()
    torch.set_num_threads(4)
    populate(read_jsonl(args.input), args.device)
