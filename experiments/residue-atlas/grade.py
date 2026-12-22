"""Score complete per-chain predictions with a paired, chain-level bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from blend import choose, combine
from controls import META, end_score
from dataset import DATA, digest, read_jsonl
from embeddings import cache_path
from train import VARIANTS, TRIM, SEEDS, check_split

BASELINES = ("end", "metapredict", "linear", "pointwise", "cnn")


def top_decile(y, p):
    # Fractional credit at the boundary avoids a bias towards the N-terminus on ties.
    k = int(np.ceil(0.1 * len(y)))
    t = np.partition(p, -k)[-k]
    return (y[p > t].sum() + (k - (p > t).sum()) * y[p == t].mean()) / k


def flatten(rows, values, trim):
    cut = slice(trim, -trim or None)
    labels = [
        np.frombuffer(r["missing"].encode(), dtype=np.uint8)[cut] - 48 for r in rows
    ]
    preds = []
    for r in rows:
        p = np.asarray(values[r["pdb"]], dtype=float)
        if p.shape != (len(r["seq"]),) or not np.isfinite(p).all():
            raise ValueError(f"invalid scores for {r['pdb']}")
        preds.append(p[cut])
    return labels, preds


def ap(rows, values, trim=TRIM):
    y, p = flatten(rows, values, trim)
    return float(average_precision_score(np.concatenate(y), np.concatenate(p)))


def bootstrap(rows, values, draws):
    """Hold the ranking fixed, reweight whole chains and collapse score ties for AP."""
    y, p = flatten(rows, values, TRIM)
    idx = np.repeat(np.arange(len(rows)), [len(a) for a in y])
    pred = np.concatenate(p)
    rank = np.argsort(-pred, kind="stable")
    labels = np.concatenate(y)[rank]
    group = idx[rank]
    ends = np.flatnonzero(np.r_[np.diff(pred[rank]) != 0, True])
    out = []
    for counts in draws:
        w = counts[group]
        totals = w.cumsum()[ends]
        hits = (w * labels).cumsum()[ends]
        if not hits[-1]:
            out.append(np.nan)
            continue
        delta = np.diff(hits, prepend=0)
        out.append((delta * (hits / np.maximum(totals, 1))).sum() / hits[-1])
    return np.array(out)


def interval(v):
    if not np.isfinite(v).any():
        raise ValueError("no positive residues in any bootstrap sample")
    return np.nanquantile(v, [0.025, 0.975]).tolist()


def summary(rows, values):
    y, p = flatten(rows, values, TRIM)
    return dict(
        interior_ap=ap(rows, values),
        all_ap=ap(rows, values, 0),
        precision_at_10pct=float(np.mean([top_decile(a, b) for a, b in zip(y, p)])),
    )


def stats(rows):
    y = np.concatenate(
        [np.frombuffer(r["missing"].encode(), dtype=np.uint8) - 48 for r in rows]
    )
    z = [r["missing"][TRIM:-TRIM] for r in rows]
    return dict(
        chains=len(rows),
        residues=len(y),
        positive=int(y.sum()),
        interior=sum(map(len, z)),
        interior_positive=sum(s.count("1") for s in z),
        chains_with_interior_gap=sum("1" in s for s in z),
    )


def grade(rows, predictions, replicates=2000):
    check_split(rows)
    train, val, test = (
        [r for r in rows if r["split"] == s] for s in ("train", "val", "test")
    )
    extras = choose(val, predictions, ap)
    predictions = dict(predictions)
    for name, spec in extras.items():
        predictions[name] = {
            i: combine(
                x, predictions["hybrid"][i], spec["hybrid_weight"], spec["window"]
            )
            for i, x in predictions["linear"].items()
        }
    validation = {k: ap(val, v) for k, v in predictions.items()}
    reference = max(BASELINES, key=validation.get)
    ans = {
        "train": stats(train),
        "val": stats(val),
        "test": stats(test),
        "reference": reference,
        "replicates": replicates,
        "scores": {},
        "comparisons": {},
        "exploratory": extras,
    }
    rng = np.random.default_rng(821)
    draws = rng.multinomial(
        len(test), np.full(len(test), 1 / len(test)), size=replicates
    )
    scores = ans["scores"]
    boots = {}
    for k, v in predictions.items():
        scores[k] = dict(val_ap=validation[k], **summary(test, v))
        if k in (
            "hybrid",
            "adam",
            reference,
            "linear",
            "blend",
            "smooth_linear",
            "metapredict",
        ):
            boots[k] = bootstrap(test, v, draws)
            scores[k]["ci95"] = interval(boots[k])
    for k, boot in boots.items():
        if k != "hybrid" and k not in extras:
            ans["comparisons"][k] = {
                "delta": scores["hybrid"]["interior_ap"] - scores[k]["interior_ap"],
                "ci95": interval(boots["hybrid"] - boot),
            }
    for k in (reference, "smooth_linear"):
        ans["comparisons"]["blend_minus_" + k] = {
            "delta": scores["blend"]["interior_ap"] - scores[k]["interior_ap"],
            "ci95": interval(boots["blend"] - boots[k]),
        }
    return ans


def collect(rows, runs, source):
    evaluation = [r for r in rows if r["split"] != "train"]
    expected = {r["pdb"] for r in evaluation}
    predictions = {
        "end": {r["pdb"]: end_score(r["seq"]) for r in evaluation},
        "metapredict": {
            r["pdb"]: np.load(cache_path(r["seq"], META)) for r in evaluation
        },
    }
    traces = []
    encoder = None
    for variant in VARIANTS:
        seeds = []
        for seed in SEEDS:
            stem = runs / f"{variant}-{seed}"
            record = json.loads(stem.with_suffix(".json").read_text())
            if encoder is None:
                encoder = record["encoder"]
            if (
                record["cohort_sha256"],
                record["variant"],
                record["seed"],
                record["encoder"],
            ) != (source, variant, seed, encoder):
                raise ValueError("incompatible run")
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
                if set(data.files) != expected:
                    raise ValueError("wrong prediction IDs")
                seeds.append(dict(data))
            record["test_interior_ap"] = ap(
                [r for r in evaluation if r["split"] == "test"], seeds[-1]
            )
            traces.append(record)
        predictions[variant] = {
            key: np.mean([s[key] for s in seeds], axis=0) for key in sorted(expected)
        }
    return predictions, traces


def archive(rows, predictions, path):
    keys = [r["pdb"] for r in rows if r["split"] != "train"]
    np.savez_compressed(
        path,
        ids=keys,
        **{k: np.concatenate([v[i] for i in keys]) for k, v in predictions.items()},
    )


def restore(rows, path):
    evaluation = [r for r in rows if r["split"] != "train"]
    ids = [r["pdb"] for r in evaluation]
    lengths = [len(r["seq"]) for r in evaluation]
    with np.load(path, allow_pickle=False) as data:
        if data["ids"].tolist() != ids:
            raise ValueError("archive has different chain order")
        return {
            k: dict(zip(ids, np.split(data[k], np.cumsum(lengths)[:-1]), strict=True))
            for k in data.files
            if k != "ids"
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=Path, default=DATA / "cohort.jsonl")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/report"))
    parser.add_argument("--replay", type=Path, help="Grade an existing score archive")
    args = parser.parse_args()
    rows = read_jsonl(args.cohort)
    source = digest(args.cohort.read_bytes())
    args.out.mkdir(exist_ok=True, parents=True)
    if args.replay:
        preds = restore(rows, args.replay)
    else:
        preds, traces = collect(rows, args.runs, source)
        (args.out / "training.json").write_text(json.dumps(traces, indent=2) + "\n")
        archive(rows, preds, args.out / "scores.npz")
    report = grade(rows, preds)
    report["cohort_sha256"] = source
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.out / "metrics.json").write_text(payload)
    print(payload)
