---
id: document-packing-intra-doc-masking
name: Best-Fit Document Packing & Intra-Document Attention Masking (with RoPE Reset)
category: data-mixing-curriculum
modalities:
  - text
  - multimodal
era: 2024
summary: "Packs multiple variable-length documents into fixed context windows without truncating them mid-sentence (Best-Fit Packing) while masking causal attention and resetting RoPE position IDs at every <EOS> document boundary so unrelated documents never contaminate each other."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Intra-Document Attention Masking
  - Best-Fit Packing
  - Block-Diagonal Causal Mask
  - Varlen FlashAttention Packing
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - rope-and-context-extension
    - sequence-length-curriculum
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Fewer Truncations Improve Language Modeling (Ding et al., AWS AI Labs, ICML 2024)"
    date: "2024-04"
    scale:
      params_total: "7B / 13B Llama-style"
      seq_len: 8192
      precision: "bf16"
    outcome: positive
    metric: "reading_comprehension_and_hallucination"
    delta: "Best-Fit Packing + intra-document masking improved reading comprehension (+4.7%), natural language inference (+9.3%), context following (+16.8%), and cut closed-domain hallucination by up to 58% vs concatenate-and-split"
    notes: "Concatenate-and-split arbitrarily chops documents across sequence boundaries, forcing models to predict completions from missing prefixes."
    source_url: "https://arxiv.org/abs/2404.10830"
    locator: "Section 3-4, Table 1-3"
  - source_label: "The Llama 3 Herd of Models (Meta — Cross-Doc Masking)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "15.6T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_stability"
    delta: "Applied intra-document attention masking across 8K-128K training; impact was minor on 8K short-context tasks but critical during 128K long-context extension"
    notes: "Prevents attention heads from learning spurious cross-document jump heuristics when packing dozens of short documents into a 128K buffer."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.3.1"
sources:
  - title: "Fewer Truncations Improve Language Modeling"
    url: "https://arxiv.org/abs/2404.10830"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "Qwen3.5 hybrid DeltaNet CP ignores packed-document boundaries"
    url: "https://github.com/PrimeIntellect-ai/prime-rl/issues/3002"
    kind: issue
  - title: "Packed SFT replay supervises targets across document boundaries"
    url: "https://github.com/allenai/Olmo-core/issues/976"
    kind: issue
---

## Mechanism

To avoid wasting GPU compute on `<PAD>` tokens, classic LLM pre-training concatenates documents with `<EOS>` separators and slices them into fixed chunks (`concatenate-then-split`). That causes **two hidden bugs**:
1. **Cross-document attention contamination:** Token 5 of Document B attends to Document A right before `<EOS>`, and its RoPE position starts at `pos = 3127` instead of `0`!
2. **Mid-document truncation:** Up to 30%–50% of long documents get sliced in half, training the model to guess missing context (directly teaching hallucination!).

**Best-Fit Packing + Intra-Document Masking** fixes both with zero padding waste:
- Use an `O(N log L)` segment-tree Best-Fit Bin-Packing pass over buffered documents so complete documents pack tightly into `[0, S]` with minimal splitting.
- Pass cumulative document lengths `cu_seqlens` directly to `flash_attn_varlen_func` (or PyTorch `flex_attention` block mask) so attention is strictly block-diagonal per document (actually **faster** than full causal attention because cross-doc tiles are skipped!).
- **Reset `position_ids` to `0`** at the start of every packed document before applying `rope-and-context-extension`!

## Minimal Clean-Room Pseudocode

```python
import torch

def compute_doc_cu_seqlens_and_pos_ids(token_ids: torch.Tensor, eos_id: int):
    # token_ids: 1D packed sequence [S]; resets position_ids to 0 after every eos_id
    S = token_ids.numel()
    is_eos = (token_ids == eos_id)
    # Document boundaries immediately follow each EOS token
    ends = (is_eos.nonzero(as_tuple=False).flatten() + 1).tolist()
    if not ends or ends[-1] != S:
        ends.append(S)
    cu_seqlens = torch.tensor([0] + ends, dtype=torch.int32, device=token_ids.device)
    pos_ids = torch.cat([torch.arange(e - s, device=token_ids.device) for s, e in zip([0] + ends[:-1], ends)])
    return cu_seqlens, pos_ids
```

## Hyperparameter Knobs & Safe Defaults

- **Never use a dense `[B, 1, S, S]` mask tensor:** Always use `flash_attn_varlen_func(cu_seqlens)` or `torch.nn.attention.flex_attention` so you get **zero HBM mask overhead and faster FLOPs** (skipping zero cross-doc blocks!).
- **EOS alignment in speedruns:** Even `modded-nanogpt` aligns batch starts with `<EOS>` and sets a max doc length to maximize clean causal prefixes.

## 100-Step Smoke Test

**Check the loss first.** Pack independent documents `[a, b, EOS]` and `[c, d]`. A perfect attention mask still lets the logit at `EOS` train on `c` if labels shift across the boundary ([OLMo-core #976](https://github.com/allenai/Olmo-core/issues/976)). Keep `b → EOS` and drop `EOS → c`. Masking the wrong side can give the right count of three targets.

Use token IDs `[0, 1, 2, 3, 4]` (EOS = 2), offsets `[0, 3, 5]` and local positions `[0, 1, 2, 0, 1]`. Run your collator and next-token loss on this fixture, substituting zero logits. For this FP32 check use plain mean cross-entropy over valid targets only, with no other masks, auxiliary losses, smoothing or external lookahead. At zero logits the gradient gives away exactly which targets got scored.

```python
import torch

def check_packed_ce(loss_for_pack):
    logits = torch.zeros(1, 5, 5, dtype=torch.float32, requires_grad=True)  # batch, time, vocab
    grad, = torch.autograd.grad(loss_for_pack(logits), logits)
    expected = torch.zeros_like(logits)
    for pos, target in [(0, 1), (1, 2), (3, 4)]:
        expected[0, pos] = 1 / 5  # uniform softmax
        expected[0, pos, target] -= 1
    torch.testing.assert_close(grad, expected / 3, rtol=1e-5, atol=1e-6)

# Reference call. Replace this lambda with your actual label, shift and loss path.
check_packed_ce(lambda z: torch.nn.functional.cross_entropy(
    z[0], torch.tensor([1, 2, -100, 4, -100])
))
```

With an internal shift, mask the label at position 3 (the first token of B). With pre-shifted targets, mask slot 2 and ignore the final slot if present. For four flat slots, pair `z[0, :-1]` with `[1, 2, -100, 4]`. To use your real vocabulary, adapt the IDs, expected pairs, device, last dimension and uniform probability (`1 / vocab_size`) together. A continuous stream may intentionally keep the boundary transition.

**Check the model separately.** Before training, test a copy with your packed kernel, dropout off and no other cross-token coupling. Use nonzero output projections, a nonzero lag tap and slow state decay where applicable. Check offsets and positions. For chunked kernels, also end A just before, at and just after a chunk boundary, with B spanning the next one. Change A’s content with its length, EOS and B fixed. Compare B’s logits across runs. Also compare each document’s logits against that document alone. This catches a fixed separator leaking through a convolution.

Project each document’s flattened FP32 logits onto a fixed random unit vector. Check for zero gradient at the other document’s post-embedding activations (include EOS). Use max absolute errors. At each tested shape and precision, compare an independent packed reference (e.g., eager block-diagonal attention and per-document convolution and state) with its own standalone runs. Before testing the candidate, set a positive logit tolerance with a small margin above the reference error. Set a positive gradient tolerance small relative to the within-document gradient of the same projection. Require both checks to pass.

**Check sensitivity.** Disable one boundary at a time for attention, causal convolution and recurrent state as applicable. For each causal leak require both a change in B’s logits versus B alone and a gradient from B back to A above their respective tolerances (aim for 10× each). If a fault goes undetected, the test is inconclusive. Fast decay can hide a missing reset ([Prime-RL #3002](https://github.com/PrimeIntellect-ai/prime-rl/issues/3002)).

## Tradeoffs, Failure Modes & Scale Behavior

- **Subtle SSM/Hybrid gotcha:** In hybrid Mamba-2 / Gated DeltaNet models (`hybrid-ssm-transformer-interleaving`), masking attention isn't enough—you must ALSO reset the recurrent state (`alpha_t = 0`) and zero out the `conv1d` buffer across `<EOS>` document boundaries!
- **Loss normalization.** With one-step targets confined to each segment and no external lookahead, `S` real tokens in `D` nonempty independent segments give `S - D` targets if every internal pair is scored. For a per-target mean with gradient-averaging DDP, first sum valid counts after masking across the update’s microbatches and data-parallel ranks. Scale each local loss sum by `dp_world_size / global_count` without another accumulation average. Skip a globally empty update. Otherwise keep empty microbatches in the backward pass, especially the final synchronized one. With all labels ignored, `reduction="sum"` gives a graph-connected zero for plain cross-entropy. An empty mean can be NaN. See [token-sum accumulation](../objectives-losses/token-sum-gradient-accumulation-fix.md).
- **Conditional tradeoff with semantic / repo-level packing:** Applying strict per-document masking across 100% of tokens disables cross-document attention benefits of `in-context-pretraining-semantic-packing` (and multi-file `repository-level-code-packing-toposort`). These are **not** mutually exclusive—simply place `cu_seqlens` mask boundaries at **chain or repository boundaries** on those shards while keeping strict document boundaries on random-pack shards.
