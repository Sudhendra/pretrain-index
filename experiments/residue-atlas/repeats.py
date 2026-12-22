"""Exploratory label audit. Alternative structures never enter training or selection."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataset import DATA, annotate, candidates, digest, download, read_jsonl, save_jsonl


def find_pairs(rows):
    pool = defaultdict(list)
    for row in candidates():
        pool[row["seq"]].append(row)
    for original in rows:
        if original["split"] != "test":
            continue
        matches = [r for r in pool[original["seq"]] if r["pdb"] != original["pdb"]]
        if matches:
            yield original, min(matches, key=lambda r: digest(r["pdb"].encode()))


def pair(rows):
    original, alternative = rows
    other = annotate(alternative, download(alternative))
    if not other or set(other["uniprot"]) != set(original["uniprot"]):
        return None
    return {
        "original": original["pdb"],
        "alternate": other["pdb"],
        "sha256": other["sha256"],
        "year": other["year"],
        "missing": other["missing"],
    }


def agreement(rows, pairs, trim=10):
    masks = {r["pdb"]: r["missing"] for r in rows if r["split"] == "test"}
    union = both = differences = total = 0
    for p in pairs:
        a = masks[p["original"]]
        b = p["missing"]
        if len(a) != len(b):
            raise ValueError("mismatched length")
        a, b = a[trim : -trim or None], b[trim : -trim or None]
        total += len(a)
        differences += a != b
        for x, y in zip(a, b):
            union += x == "1" or y == "1"
            both += x == y == "1"
    return dict(
        pairs=len(pairs),
        pairs_with_disagreement=differences,
        positions=total,
        missing_in_either=union,
        missing_in_both=both,
        discordant=union - both,
    )


if __name__ == "__main__":
    rows = read_jsonl(DATA / "cohort.jsonl")
    planned = list(find_pairs(rows))
    print("candidate pairs", len(planned), flush=True)
    with ThreadPoolExecutor(max_workers=5) as executor:
        pairs = [x for x in executor.map(pair, planned) if x]
    save_jsonl(DATA / "pairs.jsonl", pairs)
    summary = {s: agreement(rows, pairs, t) for s, t in [("interior", 10), ("all", 0)]}
    print(summary)
    Path("runs").mkdir(exist_ok=True)
    Path("runs/agreement.json").write_text(json.dumps(summary, indent=2) + "\n")
