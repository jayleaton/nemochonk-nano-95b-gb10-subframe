#!/usr/bin/env python3
"""Generate a HuggingFace tokenizer.json from a Mistral Tekken v15 tekken.json.

The Tekken vocabulary stores byte-level tokens with ranks.  Encoding is standard
byte-level BPE with merge priority equal to the token id (special tokens occupy
ids 0..999, vocab tokens ids 1000..262143).  We reconstruct the full merge table
from the vocabulary: for every multi-byte token we emit all splits (a, b) whose
concatenation is that token, ordered by the resulting token id.  This makes the
HF BPE runtime reproduce Tekken's merge priority exactly.
"""
import argparse
import base64
import json
import os


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.tekken, "r", encoding="utf-8") as f:
        d = json.load(f)

    num_special = int(d.get("config", {}).get("default_num_special_tokens", 1000))
    b2u = bytes_to_unicode()

    def bl(b):
        return "".join(b2u[x] for x in b)

    vocab_bytes = {}
    vocab = {}
    added = []
    for sp in d["special_tokens"]:
        rid = int(sp["rank"])
        vocab[sp["token_str"]] = rid
        added.append(
            {
                "id": rid,
                "content": sp["token_str"],
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    for e in d["vocab"]:
        b = base64.b64decode(e["token_bytes"])
        tid = int(e["rank"]) + num_special
        if b in vocab_bytes:
            continue
        vocab_bytes[b] = tid
        key = bl(b)
        if key in vocab:
            continue
        vocab[key] = tid

    merges = []
    seen = set()
    for b, tid in sorted(vocab_bytes.items(), key=lambda kv: kv[1]):
        if len(b) <= 1:
            continue
        for i in range(1, len(b)):
            a = b[:i]
            c = b[i:]
            if (
                a in vocab_bytes
                and c in vocab_bytes
                and vocab_bytes[a] < tid
                and vocab_bytes[c] < tid
            ):
                pair = (bl(a), bl(c))
                if pair not in seen:
                    seen.add(pair)
                    merges.append((tid, pair))
    merges.sort(key=lambda x: x[0])
    merges = [list(p) for _, p in merges]

    pattern = d.get("config", {}).get("pattern", "")
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(tok, f, ensure_ascii=False)
    print(
        f"wrote {args.out}: vocab={len(vocab)} added={len(added)} "
        f"merges={len(merges)}"
    )


if __name__ == "__main__":
    main()
