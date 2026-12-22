"""Train and select models on train/val only. Persist predictions separately from grading."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dataset import DATA, digest, read_jsonl
from embeddings import REVISION, cache_path
from model import Head, VARIANTS, features, optimizer, schedule

SEEDS = (17, 29, 43)
BATCH = 32
EPOCHS = 10
TRIM = 10


def check_split(rows):
    seen_ids, seen_seq, seen_pdb = set(), set(), set()
    for r in rows:
        if r["split"] != (
            "test" if r["year"] >= 2023 else "val" if r["year"] >= 2020 else "train"
        ):
            raise ValueError("time split violation")
        if (
            not r["uniprot"]
            or seen_ids.intersection(r["uniprot"])
            or r["seq"] in seen_seq
            or r["pdb"] in seen_pdb
        ):
            raise ValueError("missing accession or duplicate protein")
        if (
            len(r["seq"]) != len(r["missing"])
            or set(r["missing"]) - {"0", "1"}
            or len(r["seq"]) <= 2 * TRIM
        ):
            raise ValueError("invalid labels")
        seen_ids.update(r["uniprot"])
        seen_pdb.add(r["pdb"])
        seen_seq.add(r["seq"])


def tensors(row, directory):
    seq = row["seq"]
    x = torch.from_numpy(
        np.load(cache_path(seq, directory), allow_pickle=False)
    ).float()
    if x.ndim != 2 or len(x) != len(seq) or not torch.isfinite(x).all():
        raise ValueError("bad embedding")
    y = torch.tensor(list(map(int, row["missing"])), dtype=torch.float)
    return x, features(seq), y


def normalize(samples):
    train = torch.cat([e for e, _, _ in samples["train"]])
    mean = train.mean(0)
    std = train.std(0).clamp_min(1e-5)
    for split in samples.values():
        for e, _, _ in split:
            e.sub_(mean).div_(std)
    return mean, std


def batches(samples, device, generator=None):
    # Shuffle within length buckets to reduce padding without making batch order fixed.
    ids = list(range(len(samples)))
    if generator is not None:
        ids.sort(key=lambda i: len(samples[i][0]))
        for start in range(0, len(ids), 4 * BATCH):
            bucket = ids[start : start + 4 * BATCH]
            generator.shuffle(bucket)
            ids[start : start + 4 * BATCH] = bucket
    chunks = [ids[i : i + BATCH] for i in range(0, len(ids), BATCH)]
    if generator is not None:
        generator.shuffle(chunks)
    for chunk in chunks:
        x, f, y = zip(*(samples[i] for i in chunk))
        labels = pad_sequence(y, batch_first=True, padding_value=-1).to(device)
        yield (
            pad_sequence(x, batch_first=True).to(device),
            pad_sequence(f, batch_first=True).to(device),
            labels,
            labels >= 0,
        )


@torch.inference_mode()
def predict(model, samples, device):
    model.eval()
    result = []
    for x, f, _, valid in batches(samples, device):
        scores = model(x, f, valid).sigmoid().cpu()
        result.extend(p[:n].numpy() for p, n in zip(scores, valid.sum(dim=1).tolist()))
    return result


def interior(arrays):
    return np.concatenate([a[TRIM:-TRIM] for a in arrays])


def fit(samples, variant, seed, device, epochs=EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Head(variant, samples["train"][0][0].shape[1]).to(device)
    if variant == "linear":
        torch.nn.init.constant_(model.output.bias, -2.5)
    peak = 0.01 if variant == "linear" else 0.002
    opt = optimizer(model, peak)
    val_y = interior([y.numpy() for _, _, y in samples["val"]])
    total = epochs * math.ceil(len(samples["train"]) / BATCH)
    step = 0
    history = []
    best = -1
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        size = 0
        for x, f, y, valid in batches(samples["train"], device, rng):
            step += 1
            lr = peak if variant == "adam" else peak * schedule(step, total)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            logits = model(x, f, valid)
            loss = F.binary_cross_entropy_with_logits(logits[valid], y[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            n = valid.sum().item()
            running += loss.item() * n
            size += n
        val_ap = float(
            average_precision_score(
                val_y, interior(predict(model, samples["val"], device))
            )
        )
        history.append(dict(epoch=epoch, train_bce=running / size, val_ap=val_ap))
        if val_ap > best:
            best = val_ap
            best_epoch = epoch
            weights = deepcopy(model.state_dict())
    model.load_state_dict(weights)
    info = dict(
        selected_epoch=best_epoch,
        val_ap=best,
        history=history,
        seed=seed,
        variant=variant,
        seconds=round(time.perf_counter() - start, 2),
        steps=step,
        parameters=sum(p.numel() for p in model.parameters()),
        peak_lr=peak,
    )
    return model, info


def train(args):
    torch.set_num_threads(args.threads)
    rows = read_jsonl(args.cohort)
    check_split(rows)
    subsets = {
        s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")
    }
    samples = {
        s: [tensors(r, args.embeddings) for r in group] for s, group in subsets.items()
    }
    mean, std = normalize(samples)
    args.out.mkdir(parents=True, exist_ok=True)
    source = digest(args.cohort.read_bytes())
    for variant in args.variants:
        for seed in args.seeds:
            model, info = fit(samples, variant, seed, args.device)
            info.update(cohort_sha256=source, encoder=args.embeddings.name)
            stem = args.out / f"{variant}-{seed}"
            weights = {
                k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
            }
            save_file(
                {**weights, "mean": mean, "std": std},
                str(stem.with_suffix(".safetensors")),
                metadata={
                    "variant": variant,
                    "encoder": args.embeddings.name,
                    "cohort": source,
                },
            )
            outputs = {}
            for split in ("val", "test"):
                scores = predict(model, samples[split], args.device)
                outputs.update(
                    {r["pdb"]: s for r, s in zip(subsets[split], scores, strict=True)}
                )
            np.savez_compressed(stem.with_suffix(".npz"), **outputs)
            stem.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
            print(
                variant,
                seed,
                info["steps"],
                "steps",
                info["seconds"],
                "s, validation AP",
                round(info["val_ap"], 4),
                "at epoch",
                info["selected_epoch"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--embeddings", type=Path, default=DATA / REVISION)
    p.add_argument("--cohort", type=Path, default=DATA / "cohort.jsonl")
    p.add_argument("--out", type=Path, default=Path("runs"))
    train(p.parse_args())
