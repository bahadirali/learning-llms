# Phase 5 — Post-training

Shaping a pretrained model rather than building one. Focus on the *mechanisms* (loss functions, data format), demonstrated on the small GPT from earlier phases.

Planned topics:
1. SFT — supervised fine-tuning on (prompt, response) pairs, loss masked to the response
2. DPO — direct preference optimization from (prompt, chosen, rejected) triples
3. (optional) RLHF / GRPO sketch

---

## Open Questions
- _(none yet)_

## Resolved
- _(none yet)_

## Key Insights
- **SFT = next-token prediction with the prompt masked out.** Same loss as pretraining, but targets on prompt positions are set to `-100` so `F.cross_entropy(..., ignore_index=-100)` skips them — the model only gets gradient for producing the *response*. Shifted-target detail: keep target `i` only where it predicts a response token (`i >= len(prompt) - 1`); pad positions also `-100`. Demo'd a tiny GPT learning `Q:<word>\nA:<WORD>` from gibberish → perfect in ~200 steps. That's the whole SFT mechanic; everything else is data curation.
- **DPO = preferences as one classification loss, no reward model, no RL.** From triples (prompt, chosen, rejected): `L = -log σ(β·[(logπ(chosen)−logπ_ref(chosen)) − (logπ(rejected)−logπ_ref(rejected))])`. Train the policy to raise the chosen-vs-rejected log-prob margin *relative to a frozen reference* (the SFT model) — the reference term is what keeps the policy from drifting; β (~0.1) is the strength. Each response's logπ = sum of its token log-probs (response positions only). At init policy==ref so the logit is 0 and loss = `ln2 ≈ 0.693` (indifference) — a good sanity check. Demo: a case-ambivalent base (margin +0.09) → after DPO strongly prefers UPPER (margin +81). This replaces RLHF's reward-model+PPO loop with a plain supervised loss, which is why it's the common choice now.

## Experiments
- _(none yet)_
