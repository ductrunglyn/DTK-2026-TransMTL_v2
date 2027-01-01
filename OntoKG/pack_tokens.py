"""Token ids and token spans of a packed graph for one text encoder.

    python -m OntoKG.pack_tokens --pack goi_n4_train --encoder base
    python -m OntoKG.pack_tokens --pack goi_n4_train --encoder vit5 --tokenizer <dir>

Writes data/graph/<pack>.<encoder>.pkl: per article the ids of phrases, concepts and sentences, and for every phrase
its first occurrences as token spans of the concatenated sentences.
"""
import argparse
import pickle
import time
import unicodedata
from multiprocessing import Pool

import numpy as np

from OntoKG.keyphrase_graph import TU, tach
from OntoKG.pack_graph import LEN_CUM
from transmtl.preprocessing import normalize_text

LAN = 3
MAX_LEN = 1024


def nap(kieu, thu_muc):
    if kieu == "base":
        from tokenizers import ByteLevelBPETokenizer
        t = ByteLevelBPETokenizer("tokenizer/vocab.json", "tokenizer/merges.txt")
        return lambda s: (lambda e: (e.ids, e.offsets))(t.encode(s))
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(f"{thu_muc}/tokenizer.json")
    return lambda s: (lambda e: (e.ids, e.offsets))(t.encode(s, add_special_tokens=False))


def cum(s):
    if s not in BO:
        BO[s] = (MA((" " if KIEU == "base" else "") + s)[0][:LEN_CUM] + [0] * LEN_CUM)[:LEN_CUM]
    return BO[s]


def mot(i):
    b = BAI[i]
    vt, m = {}, 0
    for n, k in enumerate(b["ks"]):
        t = tach(k)
        if t:
            vt.setdefault(t, []).append(n); m = max(m, len(t))
    ids, o, sp = [], 0, [[] for _ in b["ks"]]
    for j, c in enumerate(b["cau"]):
        s = (" " if j and KIEU == "base" else "") + normalize_text(unicodedata.normalize("NFC", c))
        d, of = MA(s)
        a0, a1 = np.array([x[0] for x in of], int), np.array([x[1] for x in of], int)
        w = [(x.group().lower(), x.start(), x.end()) for x in TU.finditer(s)]
        for a in range(len(w)):
            for n in range(1, m + 1):
                if a + n > len(w):
                    break
                for k in vt.get(tuple(x[0] for x in w[a:a + n]), ()):
                    if len(sp[k]) < LAN:
                        x, y = int(np.searchsorted(a1, w[a][1], "right")), int(np.searchsorted(a0, w[a + n - 1][2], "left"))
                        if y > x and o + y <= MAX_LEN:
                            sp[k].append((o + x, o + y))
        ids.append(np.array(d, np.int32)); o += len(d)
    return {"tok_t": np.array([cum(k) for k in b["ks"]], np.int32).reshape(-1, LEN_CUM), "tok_k": np.array([cum(k) for k in b["kn"]], np.int32).reshape(-1, LEN_CUM),
            "ids": ids, "vt": np.array([(x + [(-1, -1)] * LAN)[:LAN] for x in sp], np.int16).reshape(-1, LAN, 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--encoder", choices=["base", "vit5"], required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    BAI = pickle.load(open(f"data/graph/{a.pack}.pkl", "rb"))["bai"]
    BO, KIEU, MA = {}, a.encoder, nap(a.encoder, a.tokenizer)
    with Pool(a.jobs) as p:
        ra = p.map(mot, range(len(BAI)), chunksize=40)
    pickle.dump(ra, open(f"data/graph/{a.pack}.{a.encoder}.pkl", "wb"), protocol=5)
    n = np.array([sum(map(len, r["ids"])) for r in ra])
    print(f"{a.pack}.{a.encoder} | {n.mean():.0f} tokens/article, {np.mean(n > MAX_LEN):.1%} over {MAX_LEN} | phrases with a span {np.mean(np.concatenate([r['vt'][:, 0, 0] >= 0 for r in ra])):.1%} | {time.time() - t0:.0f} s", flush=True)
