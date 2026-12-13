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

## Experiments
- _(none yet)_
