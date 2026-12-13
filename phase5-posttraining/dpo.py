"""DPO demo: shift a case-ambivalent base model to prefer UPPERCASE answers.

Direct Preference Optimization — no reward model, no RL loop, just a loss on
(prompt, chosen, rejected) triples, anchored to a frozen reference model.

    L = -log sigmoid( beta * [ (logp_pi(chosen) - logp_ref(chosen))
                              - (logp_pi(rejected) - logp_ref(rejected)) ] )

Preference here: chosen = UPPER response, rejected = lower response.
"""
import copy
import random
import torch
from torch.nn import functional as F

from sft import GPT, encode, WORDS, device   # reuse the tiny model + vocab


def pair(word):
    prompt = f"Q:{word}\nA:"
    return prompt, f"{word.upper()}\n", f"{word.lower()}\n"   # prompt, chosen, rejected


def seq_logprob(model, prompt, response):
    """Sum of log p(response tokens | prompt) under `model`."""
    ids = encode(prompt + response)
    x = torch.tensor([ids[:-1]], device=device)
    y = torch.tensor([ids[1:]], device=device)
    logits, _ = model(x)
    logp = F.log_softmax(logits, dim=-1)[0]
    tok_logp = logp[range(y.shape[1]), y[0]]        # logprob of each actual next token
    L = len(encode(prompt))
    return tok_logp[L - 1:].sum()                   # response tokens only


def train_base(steps=800):
    """SFT a model to answer UPPER or lower at random -> case-ambivalent base."""
    m = GPT().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(steps):
        word = random.choice(WORDS)
        prompt = f"Q:{word}\nA:"
        resp = (word.upper() if random.random() < 0.5 else word.lower()) + "\n"
        ids = encode(prompt + resp)
        L = len(encode(prompt))
        x = torch.tensor([ids[:-1]], device=device)
        y = torch.tensor([[t if i >= L - 1 else -100 for i, t in enumerate(ids[1:])]], device=device)
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m


@torch.no_grad()
def mean_margin(model):
    """Avg (logp(chosen) - logp(rejected)); >0 means it prefers UPPER."""
    total = 0.0
    for w in WORDS:
        prompt, chosen, rejected = pair(w)
        total += (seq_logprob(model, prompt, chosen) - seq_logprob(model, prompt, rejected)).item()
    return total / len(WORDS)


if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)

    policy = train_base()
    ref = copy.deepcopy(policy)                      # frozen reference
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()

    print(f"margin before DPO: {mean_margin(policy):+.3f}  (~0 = ambivalent)")

    beta = 0.1
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    for step in range(400):
        prompt, chosen, rejected = pair(random.choice(WORDS))
        pc, pr = seq_logprob(policy, prompt, chosen), seq_logprob(policy, prompt, rejected)
        with torch.no_grad():
            rc, rr = seq_logprob(ref, prompt, chosen), seq_logprob(ref, prompt, rejected)
        logit = beta * ((pc - rc) - (pr - rr))      # the DPO objective
        loss = -F.logsigmoid(logit)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"step {step}: dpo loss {loss.item():.3f}")

    print(f"margin after DPO:  {mean_margin(policy):+.3f}  (>0 = now prefers UPPER)")
