# Phase 3 — nanoGPT & BPE Tokenizer

Track: **interleave why + build** (as in Phase 2). The distinctive new component is the **BPE tokenizer** — replacing the Phase-1/2 character-level vocab (65 tokens) with real subword tokenization, built from scratch (Karpathy's "Let's build the GPT Tokenizer" / minbpe).

Planned topics:
1. BPE from scratch — the merge algorithm, train/encode/decode
2. GPT-2-style regex splitting + special tokens
3. (optional) Train the Phase-2 GPT on BPE tokens; compare to char-level

---

## Open Questions

_Things I hit but didn't fully resolve. Log here instead of pushing past them._

- _(none yet)_

## Resolved

_Open questions once answered, with a one-line summary of the resolution and where the discussion lives (commit / file / date)._

- _(none yet)_

## Key Insights

_Non-obvious takeaways worth remembering. "The thing I wish someone had told me."_

- **BPE = greedy compression that learns a subword vocab.** Start from the 256 bytes (GPT-2 choice → zero OOV ever, any language/emoji is just bytes), repeatedly find the most frequent adjacent pair and mint a new token for it; the ordered list of merges *is* the tokenizer. **Merges compound** — later merges combine earlier merged tokens (`t`+`h`→`th`, then `th`+`e `→…), so BPE builds a hierarchy of ever-longer units. Subword is the sweet spot between char-level (sequences too long, no word units) and word-level (vocab explodes, OOV on unseen words). Impl: `get_stats` (count pairs with `zip(ids,ids[1:])`), `merge` (manual `while` loop since a match advances by 2), `encode` applies merges by **lowest merge-index first** (earliest learned) to match training, `decode` builds `id→bytes` vocab (`vocab[idx]=vocab[a]+vocab[b]`) and UTF-8-decodes with `errors='replace'`. **Why it matters:** 256 merges → 1.96× compression on Shakespeare (1.1M bytes → 568K tokens) → ~half the sequence length → ~4× less attention compute (O(T²)) and more text per context. GPT-2's 50257 vocab gets ~4×.

## Experiments

_What I changed, what I expected, what I observed, what I learned. Link to the script / commit._

- _(none yet)_
