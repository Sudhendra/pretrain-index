# Residue Atlas

**Can a model predict where a protein structure will have gaps, even away from the chain ends?**

Residue Atlas combines a frozen ESM-2 protein language model with a small gated convolutional network. It predicts which residues lack an observed alpha-carbon coordinate in an X-ray structure. The project includes a public dataset, a reproducible benchmark, trained heads and a check on the consistency of the experimental labels.

[Methods and setup](METHOD.md) · [Evaluation protocol](PROTOCOL.md) · [Metrics](results/metrics.json) · [Training curves](results/training.json) · [Checkpoint files](results/)

## The same protein can have two answers

In 95 pairs of structures with identical amino acid sequences and matching UniProt accessions, 35 pairs disagreed at one or more interior positions. Of the 893 positions missing in either observation, **242 (27.1%) were missing in just one**. A sequence-only predictor must give the same score for both.

![Two observations of the same sequence and the hybrid score at each position](results/example.svg)

[9NJN](https://www.rcsb.org/structure/9NJN) and [3POZ](https://www.rcsb.org/structure/3POZ) are human EGFR structures. This example was chosen for its 46 discordant interior positions, the most in the paired subset. The two deposits need not be independent experiments. The result describes observability in these structures and cannot establish intrinsic disorder.

## Benchmark

We used the [January 2026 wwPDB snapshot on AWS](https://registry.opendata.aws/pdb-3d-structural-biology-data/) to select 906 human protein chains with 204,498 residues. The supervised split filters similar sequences and duplicate accessions. The test period covers 2023–2025. The primary score is pooled average precision (AP) after trimming ten residues from both ends. Only 1,634 of 41,794 interior positions were positive (3.91%). A ranking driven by terminal tags can look much better when scored on all residues.

| Partition | Accession years | Chains | Residues | Missing interior / interior |
|---|---|---:|---:|---:|
| Train | 2000–2019 | 564 | 125,028 | 5,308 / 113,748 |
| Validation | 2020–2022 | 149 | 33,816 | 1,444 / 30,836 |
| Test | 2023–2025 | 193 | 45,654 | 1,634 / 41,794 |

### Held-out results

| Method | Validation AP, interior | Test AP, interior | Test AP, full chain | Test precision, top 10% |
|---|---:|---:|---:|---:|
| Distance to the nearest end | 0.1097 | 0.0918 | 0.3265 | 0.1220 |
| metapredict V3 (disorder proxy) | 0.5012 | 0.4046 | 0.5434 | 0.1890 |
| ESM-2 linear probe | 0.4377 | 0.4843 | 0.6503 | 0.1992 |
| ESM-2 nonlinear probe with end features | 0.4304 | 0.4834 | 0.6554 | 0.1979 |
| Sequence CNN with end features | 0.3532 | 0.3453 | 0.5692 | 0.1698 |
| ESM-2 + gated CNN · Adam | 0.4680 | 0.5129 | 0.6715 | 0.2047 |
| ESM-2 + gated CNN · AdamW | 0.4356 | 0.5139 | 0.6722 | 0.2040 |

Learned scores are means over three seeds, with checkpoints selected on validation AP. Top-decile precision is averaged over chains. Metapredict targets disorder, so its row measures transfer to a different label.

- **Primary comparison.** The validation-selected baseline was metapredict V3 (disorder proxy). Hybrid minus this baseline was +0.1094 AP (95% paired bootstrap interval +0.0359 to +0.1785). The interval favors the hybrid on this cohort.
- **Same encoder.** The hybrid exceeded the linear ESM-2 probe by 0.0296 AP (95% paired bootstrap interval +0.0028 to +0.0529). A five-position moving average narrowed the difference, as shown below.
- **Optimization control.** Relative to fixed-rate Adam, AdamW with a decay mask and warmup followed by cosine decay gave +0.0010 AP (95% paired bootstrap interval -0.0163 to +0.0177). The interval includes zero, so the direction of the effect is uncertain.
- **Repeatability check.** On the 95 matched sequences, swapping only the coordinate labels changed hybrid AP from 0.5356 to 0.4918. [See all sensitivity checks](results/sensitivity.json).
- **Seed variation.** Individual hybrid test AP values were 0.5073, 0.5009, 0.4868. The intervals above use 2,000 whole-chain resamples and condition on the fitted models.

### Exploratory ensemble

A second experiment combines the ESM-2 linear probe with the hybrid. The validation search chose 25% hybrid weight with a window of 5 positions. Both components also receive a separate window search for comparison. This experiment was added after the first validation run and is outside the primary protocol.

| Method | Validation AP, interior | Test AP, interior | Test AP, full chain | Test precision, top 10% |
|---|---:|---:|---:|---:|
| Window search on linear probe | 0.4632 | 0.5038 | 0.6658 | 0.2063 |
| Window search on hybrid | 0.4414 | 0.5172 | 0.6748 | 0.2052 |
| Validation-selected blend | 0.4588 | 0.5113 | 0.6717 | 0.2065 |

The difference between the blend and the window-tuned linear probe was +0.0074 AP (95% paired bootstrap interval -0.0003 to +0.0149). An independent data freeze is needed to confirm any improvement.

## What the index contributed

The [stack audit](results/stack.json) resolves six techniques from this repository to their local Markdown files and checks prerequisites and conflicts. The hybrid uses two dilated convolutions with pre-RMSNorm and SwiGLU gating. Its 33,985 trainable parameters combine one-hot residue identity and distance to each terminus with 320-dimensional ESM-2 embeddings. We trained the heads on CPU. ESM-2 weights remained frozen.

## Run it

After [installing the pinned requirements](METHOD.md), run the following from this directory.

```sh
python grade.py --cohort results/cohort.jsonl --replay results/scores.npz
python -m pytest -q
```

[Rebuild from AWS, score a new chain, or evaluate another encoder](METHOD.md). The public pilot makes no claim about EDEN, BaseData, novel families or state-of-the-art accuracy.

## Next experiment

In a new family-held-out sample, separate repeatably missing positions from those observed inconsistently. Compare checkpoint rankings on the two groups. This would test whether an improvement reflects reproducible structural information or sensitivity to a particular deposit.
