"""Pin a wwPDB snapshot, choose sequences blind to coordinates and recover C-alpha masks."""

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen

import gemmi
import parasail

DATA = Path("data")
BASE = "https://pdbsnapshots.s3.amazonaws.com/20260101/pub/pdb"
INDEX = {
    "index/entries.idx": "a53d64714bc5ecfce1f0924c6f0ada08666c325098cd5b165c43002fc53dc797",
    "pdb_seqres.txt.gz": "e3babb9599a7892b40ae32144b38681a68525cff78389494fa24826768127a75",
}
AA = "ACDEFGHIKLMNPQRSTVWY"
LIMITS = {"test": 200, "val": 150, "train": 650}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, path, sha=None):
    """Cache only complete downloads. Keep TLS verification enabled."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (not sha or digest(path.read_bytes()) == sha):
        return path
    for attempt in range(5):
        try:
            with urlopen(url, timeout=100) as stream:
                raw = stream.read()
            if sha and digest(raw) != sha:
                raise ValueError(f"checksum mismatch for {url}")
            if path.suffix == ".gz":
                gzip.decompress(raw)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
            return path
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def candidates():
    for name, sha in INDEX.items():
        fetch(f"{BASE}/derived_data/{name}", DATA / Path(name).name, sha)
    entries = {}
    for line in (DATA / "entries.idx").read_text(encoding="latin1").splitlines():
        fields = line.strip().split("\t")
        if (
            len(fields) != 8
            or fields[7] != "X-RAY DIFFRACTION"
            or fields[4] != "Homo sapiens"
        ):
            continue
        try:
            resolution = float(fields[6])
            year = 2000 + int(fields[2][-2:])
        except ValueError:
            continue
        if 0 < resolution <= 2.5 and 2000 <= year <= 2025:
            entries[fields[0].lower()] = year
    chains = defaultdict(list)
    with gzip.open(DATA / "pdb_seqres.txt.gz", "rt", encoding="latin1") as f:
        for header, seq in zip(f, f, strict=True):
            key, chain = header.split()[0][1:].split("_", 1)
            if key in entries:
                chains[key].append(
                    (chain, seq.strip() if "mol:protein" in header else "")
                )
    for key, pairs in chains.items():
        if len(pairs) != 1:
            continue
        chain, seq = pairs[0]
        if 70 <= len(seq) <= 400 and set(seq) <= set(AA):
            year = entries[key]
            split = "test" if year >= 2023 else "val" if year >= 2020 else "train"
            yield dict(pdb=key, chain=chain, year=year, split=split, seq=seq)


def related(a, b):
    # Local, gapped alignment. Span is in alignment columns, not query coverage.
    hit = parasail.sw_stats_striped_16(a, b, 11, 1, parasail.blosum62)
    if hit.saturated:
        raise ArithmeticError("alignment saturated")
    return (
        hit.length >= 0.60 * min(len(a), len(b)) and hit.matches >= 0.30 * hit.length
    ) or (hit.matches >= 40 and hit.matches >= 0.50 * hit.length)


def select(pool):
    """Prioritize recent entries, remove near duplicates within and across partitions."""
    out, seen = [], set()
    for split, limit in LIMITS.items():
        accepted = 0
        for row in sorted(pool, key=lambda row: digest(row["pdb"].encode())):
            if row["split"] != split:
                continue
            seq = row["seq"]
            words = {seq[i : i + 6] for i in range(len(seq) - 5)}
            if len(words & seen) > 0.09 * len(words):
                continue
            if any(related(seq, old["seq"]) for old in out):
                continue
            out.append(row)
            seen.update(words)
            accepted += 1
            if accepted == limit:
                break
        print(split, accepted, flush=True)
    return out


def download(row):
    key = row["pdb"]
    name = key + ".cif.gz"
    return fetch(
        f"{BASE}/data/structures/divided/mmCIF/{key[1:3]}/{name}", DATA / "cif" / name
    )


def save_jsonl(file, rows):
    file.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in rows))


def read_jsonl(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


def prepare(workers):
    selection = DATA / "selection.jsonl"
    if not selection.exists():
        pool = list(candidates())
        print("candidates", len(pool), flush=True)
        save_jsonl(selection, select(pool))
    rows = read_jsonl(selection)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = {executor.submit(download, row): row["pdb"] for row in rows}
        for i, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failures.append((jobs[job], str(job.exception())))
            if i % 50 == 0:
                print(i, "processed,", len(failures), "errors", flush=True)
    if failures:
        raise RuntimeError(f"Rerun to retry failed downloads: {failures[:5]}")
    return rows


def annotate(row, path):
    block = gemmi.cif.read(str(path)).sole_block()
    seq = row["seq"]
    if block.name.lower() != row["pdb"]:
        raise ValueError(f"unexpected entry {block.name}")
    canon = gemmi.cif.as_string(
        block.find_value("_entity_poly.pdbx_seq_one_letter_code_can")
    )
    if "".join(canon.split()) != seq:
        return None
    # Use label_seq_id, never author residue numbers (may skip or contain insertions).
    columns = [
        "auth_asym_id",
        "label_seq_id",
        "label_atom_id",
        "type_symbol",
        "occupancy",
        "pdbx_PDB_model_num",
    ]
    observed = set()
    for chain, pos, atom, element, occ, model in block.find("_atom_site.", columns):
        if (
            chain == row["chain"]
            and model == "1"
            and atom == "CA"
            and element == "C"
            and pos.isdigit()
            and float(occ) > 0
        ):
            observed.add(int(pos))
    if not observed or min(observed) < 1 or max(observed) > len(seq):
        raise ValueError(f"invalid residue mapping in {path}")
    ids = sorted(
        {
            acc.split("-")[0]
            for db, acc in block.find("_struct_ref.", ["db_name", "pdbx_db_accession"])
            if db == "UNP" and acc not in (".", "?")
        }
    )
    missing = "".join("0" if i in observed else "1" for i in range(1, len(seq) + 1))
    return dict(row, missing=missing, uniprot=ids, sha256=digest(path.read_bytes()))


def label(rows):
    used = set()
    counts = Counter()
    accepted = []
    for row in rows:
        item = annotate(row, download(row))
        if item is None:
            counts["sequence mismatch"] += 1
        elif not item["uniprot"]:
            counts["no UniProt"] += 1
        elif used.intersection(item["uniprot"]):
            counts["repeat UniProt"] += 1
        else:
            used.update(item["uniprot"])
            counts[row["split"]] += 1
            accepted.append(item)
    print(dict(counts))
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    save_jsonl(DATA / "cohort.jsonl", label(prepare(args.workers)))
