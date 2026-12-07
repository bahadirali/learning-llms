# learning-llms

Building the modern LLM stack from scratch in PyTorch — autograd, a GPT, a Llama-style modernization, and a GPT-2-class BPE tokenizer — every component implemented from primitives and understood, not imported as a black box.

No `transformers`, no `tiktoken`, no `lightning`. The point was to understand the math and the systems tradeoffs well enough to *modify* architectures, not just use them.

## Highlights

- **A char-level GPT built from autograd up** that trains to **1.62 val loss** on tiny-shakespeare and generates coherent play dialogue — starting from a hand-written reverse-mode autograd engine (micrograd), through bigram and MLP language models, to a full transformer.
- **Modernized that GPT into a Llama-style architecture**, one component at a time, measuring each: RMSNorm, RoPE, SwiGLU, grouped-query attention, and a KV cache verified correct to `3.8e-6`. Val loss **1.62 → 1.52**.
- **A GPT-2-class BPE tokenizer from scratch** — byte-level merges, GPT-2 regex pre-tokenization, and special tokens — reaching ~2× sequence compression.

## Results at a glance

**Language-modeling loss ladder (char-level tiny-shakespeare, lower is better):**

| Model | Val loss | Note |
|-------|---------|------|
| Count bigram | 2.45 | matches the closed-form MLE |
| Neural bigram | 2.45 | gradient descent rediscovers the MLE |
| MLP (Bengio 2003) | 2.17 | context window + learned embeddings |
| GPT (char-level transformer) | 1.62 | self-attention, generates Shakespeare |
| + RMSNorm | 1.61 | same quality, cheaper |
| + RoPE | 1.54 | relative position; fewer params, no length cap |
| + SwiGLU | 1.52 | gated FFN at matched cost |
| + GQA + KV cache | 1.52 | 3× smaller KV cache, O(1) decode |

**From the final GPT:**
```
JOHN OF GAUNT:
There's you to him; I would destrain with world.

CLARENCE:
Lady lord.

SICINIUS:
When avoid that is the ground:
For him, marry, slaughters; therefore he seestend.
```

## What's in each phase

### Phase 1 — Foundations (`phase1-foundations/`)
From autograd to a working GPT.
- `micrograd/` — a scalar reverse-mode autograd engine (`Value` with `backward`), gradient-checked against PyTorch.
- `makemore/` — bigram (count + neural), then an MLP; covers cross-entropy/NLL, the MLE↔gradient-descent equivalence, initialization, BatchNorm, and training diagnostics (the update-to-data ratio).
- `gpt/` — a char-level transformer: token + position embeddings, multi-head self-attention, residuals, LayerNorm, dropout. Trains to 1.62 and generates Shakespeare.

### Phase 2 — Transformer architecture (`phase2-transformers/`)
Modernizing the GPT-2-era GPT into a Llama-style model, with the *why* behind each swap:
- **RMSNorm** (vs LayerNorm) · **RoPE** (vs learned position embeddings) · **SwiGLU** (vs ReLU FFN) · **grouped-query attention** · **KV cache** for incremental decoding.
- Includes a measured finding on RoPE length extrapolation (removing the position cap ≠ being able to use longer context).

### Phase 3 — BPE tokenizer (`phase3-nanogpt/`)
A tokenizer with everything GPT-2 has, built from bytes up: the merge algorithm, regex pre-tokenization (so merges don't cross word/punctuation boundaries), special tokens, and encode/decode — reaching ~2× compression on Shakespeare.

Each phase has a `notes.md` with the non-obvious takeaways ("the thing I wish someone had told me"), and the git history is commit-by-commit so the work reads as a progression.

## Roadmap

| Phase | Focus | Status |
|-------|-------|--------|
| 1 | Math + PyTorch foundations (Karpathy Zero to Hero) | ✅ Complete |
| 2 | Neural language models & transformer architecture | ✅ Complete |
| 3 | Build a GPT from scratch (nanoGPT, BPE tokenizer) | ✅ Tokenizer complete |
| 4 | Pretraining at scale (data pipelines, distributed training) | ⚪ Planned |
| 5 | Post-training: SFT, RLHF, DPO, GRPO | ⚪ Planned |
| 6 | Inference optimization & modern architecture variants | ⚪ Planned |

## Stack

Python 3.11+, PyTorch (CUDA). Trained locally on a single RTX 3050 Ti; no high-level training libraries.

## Sources

Karpathy's [Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) and [nanoGPT](https://github.com/karpathy/nanoGPT); *Attention Is All You Need* (Vaswani et al., 2017) and follow-ons (LLaMA, RoPE, GQA, SwiGLU papers); [Stanford CS336](https://stanford-cs336.github.io/).
