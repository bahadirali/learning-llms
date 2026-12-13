"""SFT demo: fine-tune a tiny char-level transformer to follow a simple
instruction, training only on the response tokens (prompt loss masked).

Task: given  "Q:<word>\nA:"  produce the word uppercased, then a newline.
    Q:cat\nA:CAT\n
Simple enough that a tiny model learns it in seconds, so the SFT mechanic
(loss masking) is what we're actually studying.
"""
import random
import torch
import torch.nn as nn
from torch.nn import functional as F

# --- synthetic instruction data ---
WORDS = [
    "cat", "dog", "fox", "sun", "map", "ice", "key", "owl", "jam", "bee",
    "tree", "lake", "wind", "gold", "ship", "star", "bone", "leaf", "rain", "fire",
    "stone", "cloud", "river", "flame", "horse", "bread", "glass", "light", "sword", "crown",
]

def make_example(word):
    prompt = f"Q:{word}\nA:"
    response = f"{word.upper()}\n"
    return prompt, response

# --- char vocab over the whole task space ---
chars = sorted(set("".join(WORDS) + "".join(w.upper() for w in WORDS) + "Q:A\n"))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
vocab_size = len(chars)
encode = lambda s: [stoi[c] for c in s]
decode = lambda t: "".join(itos[i] for i in t)

# --- config / device ---
block_size = 32
n_embd, n_head, n_layer = 64, 4, 2
device = "cuda" if torch.cuda.is_available() else "cpu"


# --- SFT batch with PROMPT LOSS MASKED (-100 = ignored by cross_entropy) ---
def make_batch(bs):
    X, Y = [], []
    for _ in range(bs):
        word = random.choice(WORDS)
        prompt, response = make_example(word)
        full = encode(prompt + response)
        L = len(encode(prompt))
        x, y = full[:-1], full[1:]
        # keep a target only where it predicts a RESPONSE token (i+1 >= L)
        y = [t if i >= L - 1 else -100 for i, t in enumerate(y)]
        pad = block_size - len(x)
        X.append((x + [0] * pad)[:block_size])
        Y.append((y + [-100] * pad)[:block_size])
    return torch.tensor(X, device=device), torch.tensor(Y, device=device)


# --- a compact from-scratch GPT (same architecture as earlier phases, trimmed) ---
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = nn.ModuleDict(dict(
            q=nn.Linear(n_embd, n_embd), k=nn.Linear(n_embd, n_embd),
            v=nn.Linear(n_embd, n_embd), proj=nn.Linear(n_embd, n_embd)))
        self.ff = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                nn.Linear(4 * n_embd, n_embd))
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def sa(self, x):
        B, T, C = x.shape
        hs = C // n_head
        q, k, v = (self.attn[n](x).view(B, T, n_head, hs).transpose(1, 2) for n in "qkv")
        w = q @ k.transpose(-2, -1) * hs ** -0.5
        w = w.masked_fill(self.tril[:T, :T] == 0, float("-inf")).softmax(-1)
        out = (w @ v).transpose(1, 2).reshape(B, T, C)
        return self.attn["proj"](out)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(Block() for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1),
                                   ignore_index=-100)   # masked positions skipped
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=8):
        for _ in range(max_new):
            logits, _ = self(idx[:, -block_size:])
            nxt = logits[:, -1, :].argmax(-1, keepdim=True)   # greedy
            idx = torch.cat([idx, nxt], 1)
            if nxt.item() == stoi["\n"]:
                break
        return idx


def answer(model, word):
    idx = torch.tensor([encode(f"Q:{word}\nA:")], device=device)
    out = model.generate(idx)[0].tolist()
    return decode(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = GPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    print("before SFT:", repr(answer(model, "cat")))
    for step in range(1000):
        xb, yb = make_batch(64)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"step {step}: loss {loss.item():.3f}")
    print("after SFT: ", repr(answer(model, "cat")),
          repr(answer(model, "river")), repr(answer(model, "gold")))

