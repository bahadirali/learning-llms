import os
import regex as re

# GPT-2's pre-tokenization split: contractions, letter runs, number runs,
# punctuation runs, whitespace. BPE runs WITHIN each chunk, never across.
SPLIT_PATTERN = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# --- training text, as raw UTF-8 byte ids (base vocabulary = 0..255) ---
path = os.path.join(os.path.dirname(__file__), 'input.txt')
with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

ids = list(text.encode('utf-8'))   # bytes -> list of ints in [0, 255]


def get_stats(ids, counts=None):
    """Count adjacent pairs. Pass `counts` to accumulate across several chunks."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):          # every adjacent pair
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    """Replace every occurrence of `pair` in `ids` with the single new token `idx`."""
    new_ids = []
    i = 0
    while i < len(ids):
        # if the pair matches here, emit the merged token and skip both
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def train(text, vocab_size, verbose=False):
    """Learn BPE merges from `text` until the vocab reaches `vocab_size`.
    Splits by the GPT-2 regex first; merges never cross a chunk boundary.
    Returns the ordered merge rules {(a, b): new_id}."""
    assert vocab_size >= 256
    num_merges = vocab_size - 256
    chunks = SPLIT_PATTERN.findall(text)                 # pre-tokenize into chunks
    ids = [list(ch.encode('utf-8')) for ch in chunks]    # a list of per-chunk id lists
    merges = {}                                          # (a, b) -> new token id, in learned order
    for i in range(num_merges):
        stats = {}
        for chunk in ids:
            get_stats(chunk, stats)                      # accumulate pairs across chunks
        pair = max(stats, key=stats.get)                 # the most frequent adjacent pair
        idx = 256 + i                                    # mint a new id above the byte range
        ids = [merge(chunk, pair, idx) for chunk in ids] # apply within every chunk
        merges[pair] = idx
        if verbose and (i < 3 or i >= num_merges - 3):
            print(f"merge {i+1:>3}/{num_merges}: {pair} -> {idx}  ({stats[pair]} occurrences)")
    return merges


def build_vocab(merges, special=None):
    """id -> bytes. Bytes 0..255 are themselves; merged ids are the concatenation;
    special tokens map to their literal UTF-8 bytes so decode can round-trip them."""
    vocab = {idx: bytes([idx]) for idx in range(256)}
    for (a, b), idx in merges.items():       # merges is ordered, so a,b already defined
        vocab[idx] = vocab[a] + vocab[b]
    for s, idx in (special or {}).items():
        vocab[idx] = s.encode('utf-8')
    return vocab


def decode(ids, vocab):
    """ids -> text. Look up each id's bytes, concatenate, UTF-8 decode."""
    data = b''.join(vocab[i] for i in ids)
    return data.decode('utf-8', errors='replace')


def encode_chunk(chunk_bytes, merges):
    """One chunk's bytes -> ids. Apply merges in learned order (earliest first)."""
    ids = list(chunk_bytes)
    while len(ids) >= 2:
        stats = get_stats(ids)
        # pick the mergeable pair with the lowest merge index (learned earliest)
        pair = min(stats, key=lambda p: merges.get(p, float('inf')))
        if pair not in merges:
            break                            # nothing left to merge in this chunk
        ids = merge(ids, pair, merges[pair])
    return ids


def encode(text, merges):
    """text -> ids. Split by the GPT-2 regex, BPE each chunk, concatenate."""
    ids = []
    for ch in SPLIT_PATTERN.findall(text):
        ids.extend(encode_chunk(ch.encode('utf-8'), merges))
    return ids


def encode_special(text, merges, special):
    """Like encode, but first carve out special-token strings and emit their
    reserved ids directly (never run through BPE). `special` is {str: id}."""
    if not special:
        return encode(text, merges)
    # split while KEEPING the special-token delimiters (the capture group)
    pattern = "(" + "|".join(re.escape(s) for s in special) + ")"
    ids = []
    for part in re.split(pattern, text):
        if part in special:
            ids.append(special[part])        # reserved id, bypasses merges
        elif part:
            ids.extend(encode(part, merges))  # ordinary BPE
    return ids


if __name__ == '__main__':
    print(f"text chars: {len(text)}, byte ids: {len(ids)}")
    merges = train(text, vocab_size=512, verbose=True)
    print(f"learned {len(merges)} merges, vocab size {256 + len(merges)}")

    vocab = build_vocab(merges)
    sample = "The quick brown fox jumps over the lazy dog."
    enc = encode(sample, merges)
    dec = decode(enc, vocab)
    print(f"\nsample: {sample!r}")
    print(f"encoded ({len(enc)} tokens): {enc}")
    print(f"decoded: {dec!r}")
    print(f"roundtrip ok: {dec == sample}")

    full = encode(text, merges)
    print(f"\nwhole corpus: {len(ids)} bytes -> {len(full)} tokens  "
          f"(compression {len(ids) / len(full):.2f}x)")

    # special tokens: reserve an id above the BPE vocab
    special = {"<|endoftext|>": 256 + len(merges)}   # 512
    vocab = build_vocab(merges, special)
    doc = "Hello<|endoftext|>world"
    enc = encode_special(doc, merges, special)
    dec = decode(enc, vocab)
    print(f"\nspecial: {doc!r}")
    print(f"encoded: {enc}   (<|endoftext|> = {special['<|endoftext|>']})")
    print(f"decoded: {dec!r}   roundtrip ok: {dec == doc}")
