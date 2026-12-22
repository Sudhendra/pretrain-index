# Methods and reproduction

The [protocol](PROTOCOL.md) defines the primary comparison. All scripts below run from `experiments/residue-atlas` on the research branch. The original pretraining catalog, site and Node dependencies are unchanged.

## Reproduce the released table without downloading structures

Use Python 3.12 and a fresh environment. The full requirements include metapredict, which can require a C compiler. On Linux the CPU wheels avoid GPU dependencies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m pytest -q
python index_stack.py
python grade.py --cohort results/cohort.jsonl --replay results/scores.npz --out runs/replay
diff -u results/metrics.json runs/replay/metrics.json
```

The archive contains unrounded validation and test scores in cohort order, one array for each of seven rankings. Each array concatenates residues within chains. The grader rebuilds the exploratory blends from those arrays. The [cohort](results/cohort.jsonl) records PDB ID, chain, accession year, UniProt accessions, split, full sequence, binary mask and SHA-256 of each compressed source structure. Test labels are public for auditing. Treat them as spent for subsequent optimization.

## Score a chain

```sh
SEQ=$(python -c 'import json; print(json.loads(next(open("results/cohort.jsonl")))["seq"])')
python predict.py "$SEQ" > scores.csv
python predict.py "$SEQ" --blend > blend.csv
```

The first run retrieves pinned ESM-2 files from Hugging Face. Input must be one 70–400 character string using the standard amino acid alphabet. The output gives a one-based sequence position, amino acid and relative score for missing Cα coordinates. The scores have no guarantee of probability calibration. This benchmark only covers human single-chain X-ray structures. Do not use it to infer pathogenicity, clinical impact or intrinsic disorder.

## Rebuild from public data

```sh
python dataset.py --workers 8
cmp data/cohort.jsonl results/cohort.jsonl
python repeats.py
cmp data/pairs.jsonl results/pairs.jsonl
python embeddings.py --input data/selection.jsonl
python controls.py --input data/selection.jsonl
python train.py --threads 3
python grade.py --out runs/report
```

Use an empty `data/` for a new freeze. The first command downloads two sequence and metadata indexes and 947 compressed mmCIFs. The paired audit downloads another 96. These reads need no AWS account. The pilot cached all candidate sequences before applying coordinate mapping exclusions. Only retained entries were used to fit and evaluate the heads. Numerical variation is possible across PyTorch builds, hardware and batching. Rerunning `python figure.py` regenerates the released figure and sensitivity analysis from the files under `results/`.

### Data and split audit

- Protein Data Bank 3D Structural Biology Data was accessed on 22 December 2026 from the [AWS Registry of Open Data](https://registry.opendata.aws/pdb-3d-structural-biology-data/) and is listed on [AWS Data Exchange](https://aws.amazon.com/marketplace/pp/prodview-mrycwiex6mdy6). The CC0 S3 snapshot is `s3://pdbsnapshots/20260101/pub/pdb/`. See [wwPDB attribution guidance](https://www.wwpdb.org/about/cite-us).
- Of 13,574 eligible entries, the sequence screen retained 947. Eight lacked a usable UniProt mapping and 33 shared an accession with a previously retained chain. In the resulting 906 chains, no exact sequence, PDB ID or mapped UniProt accession crosses partitions. Accessions can span several domains. `_atom_site.label_seq_id` aligns observations to the complete canonical sequence, including positions absent from the coordinate file. Positive occupancy in any alternate location counts as observed. Calcium ions are excluded by element.
- The sequence comparison uses the best local alignment and counts alignment columns, including gaps. It cannot guarantee a fold-level or domain-level holdout. The curated test set deliberately gets priority during deduplication. Neither the date split nor sequence filtering excludes prior exposure during ESM pretraining.
- For an additional repeatability check, search all eligible years for another entry with the identical sequence. Choose the lowest SHA-256 of an alternative PDB ID without looking at coordinates and require identical mapped accession sets. Of 96 potential pairs, 95 passed. These are separate deposits and may share data or experimental conditions. They never enter training as repeats. The matched subset is enriched for frequently studied proteins.

### Architecture and optimization

The [frozen ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t6_8M_UR50D/tree/c731040fcd8d73dceaa04b0a8e6329b345b0f5df) produces 320-dimensional last-layer vectors. Remove special tokens, cache in FP16, and use FP32 for all head operations. Standardize each embedding dimension using training residues alone. A separate local input contains a one-hot amino acid vector and six end features, exp(−d/k) for each terminus and k in {3, 12, 40}. Add the two projected streams at width 32. Each of two residual blocks uses pre-RMSNorm, a five-position convolution, a SwiGLU gate, a projection and 15% dropout. Dilations 1 and 3 give a 17-position local receptive field alongside the contextual embeddings. Mask padding before each convolution and in the loss.

All learned heads use 10 epochs of binary cross-entropy, 32 chains per batch, length bucketing, gradient norm clipping at 1 and three seeds (17, 29, 43). AdamW uses weight decay 0.02 on matrices and kernels only. Learning rate rises linearly for 8% of steps, then follows a cosine to 10% of peak. Peak rates are 0.01 for the linear probe and 0.002 otherwise. The fixed-rate Adam comparison changes the optimizer, decay and schedule together. It cannot identify which individual change helped. Compare [the checked index entries](results/stack.json) with [the implementation](model.py). The evidence tiers describe the catalog literature. This application needs its own ablation.

The linear probe has only a scalar readout on each contextual vector. The nonlinear probe receives contextual vectors and six end features, with pointwise blocks. The local CNN drops ESM. The end-only score is 1/(1 + distance to nearer end). [Metapredict 3.1.1](https://metapredict.readthedocs.io/en/stable/faq.html) uses its V3 weights, normalized scores and no rounding. It targets a different property and is a proxy ranking only.

### Reading the results

AP is non-interpolated average precision over pooled residues. It is prevalence sensitive. A chain with no missing positions still contributes negatives. Top-decile precision averages over chains, taking the highest-scoring 10% of interior residues per chain, rounding up and sharing credit at ties. The 95% intervals are percentile intervals from 2,000 paired whole-chain bootstrap draws with seed 821. They exclude seed, cohort selection and pretraining uncertainty.

After seeing validation results from seed 17, we added a secondary fusion experiment. We combine the linear and hybrid probability scores at hybrid weights 0.25, 0.5 or 0.75 and smooth with a centered moving average of 1, 3, 5 or 9 residues, normalized at the edges. Select by validation interior AP only. Apply the same window search to each component separately. [The primary protocol](PROTOCOL.md) remains unchanged. All secondary contrasts and the [20- and 30-residue trims and alternate structures](results/sensitivity.json) are descriptive.

### Swap in another representation

Store one finite, real, L × D NumPy array per sequence under a directory named after an immutable encoder revision. Name files with `embeddings.cache_path(sequence, directory)`. Exclude BOS, EOS and all padding. Run `python train.py --embeddings PATH --out runs/other`, then `python grade.py --runs runs/other --out runs/other/report` against the same cohort. Keep the data split and training budget fixed. Record the encoder identity and any training overlap. The bundled prediction CLI targets the public ESM-2 weights only.

This is a standalone evaluation. A BaseBench integration and experiments with EDEN or BaseData would require collaboration and approved access. The project uses no proprietary Basecamp data. For background see [BaseBench methodology](https://www.basecamp-research.com/news-research/our-platform-for-benchmarking-biological-ai-models), [ESM-2](https://doi.org/10.1126/science.ade2574) and [observational ambiguity across PDB structures](https://pmc.ncbi.nlm.nih.gov/articles/PMC4815412/).
