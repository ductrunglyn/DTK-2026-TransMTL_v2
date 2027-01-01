"""Generated summaries as nodes of the article graph.

    python -m OntoKG.hypothesis_nodes --pack goi_n5_train --tag ViT5_seed42 --split train --hyps Results_Score/du_doan/ViT5_seed42_mautt_K8_train.pkl

A hypothesis is linked to the sentences it draws on, to the keyphrase nodes it mentions and to the other hypotheses.
Writes data/graph/<pack>.<tag>.gt.pkl. References are read only for the training and validation splits.
"""
import argparse
import pickle
import time
import unicodedata
from multiprocessing import Pool

import numpy as np
import pandas as pd

from OntoKG.keyphrase_graph import tach
from OntoKG.pack_tokens import nap
from OntoKG.sentence_nodes import rouge_l
from transmtl.preprocessing import normalize_text

LEN_GT = 64
COT_GT = ["logp", "dong_thuan", "dai", "lech_dai", "phu_cau", "vi_tri_cau", "phu_hai_cau_dau", "so_tk", "ngoai_bai"]
CANH_GT = ["gt_cau", "cau_gt", "gt_tk", "tk_gt", "gt_gt"]


def don(hs):
    s, o = set(), []
    for lp, _, t in hs:
        if t and t not in s:
            s.add(t); o.append((lp, t))
    return o


def mot(z):
    b, hs, noi_dung, ref = z
    if not hs:
        return None
    from transmtl.select_summary import ngoai_bai
    T = [tach(t) for _, t in hs]; C = [tach(c) for c in b["cau"]]
    M = np.array([[rouge_l(x, y) for y in T] for x in T]); n = len(T)
    R = np.array([[rouge_l(x, c) for c in C] for x in T]) if C else np.zeros((n, 1))
    lp = np.array([h[0] for h in hs])
    X = np.zeros((n, len(COT_GT)), np.float32)
    X[:, 0] = lp - lp.max(); X[:, 1] = (M.sum(1) - 1) / max(n - 1, 1)
    X[:, 4] = R.max(1); X[:, 5] = R.argmax(1) / max(len(C), 1); X[:, 6] = R[:, :2].max(1)
    e, l, w = [], [], []
    tk = [(k, " " + " ".join(tach(c)) + " ") for k, c in enumerate(b["ks"]) if tach(c)]
    for a, (t, h) in enumerate(zip(T, hs)):
        s = " " + " ".join(t) + " "
        co = [k for k, c in tk if c in s]
        X[a, 2], X[a, 3], X[a, 7], X[a, 8] = len(t) / 28, abs(len(t) - 28) / 28, np.log1p(len(co)), ngoai_bai(h[1], noi_dung)
        for k in co:
            e += [(a, k), (k, a)]; l += [2, 3]; w += [1.0, 1.0]
        for j in np.argsort(-R[a])[:3] if C else ():
            if R[a, j] > 0.1:
                e += [(a, j), (j, a)]; l += [0, 1]; w += [R[a, j]] * 2
        for c in np.argsort(-M[a])[1:4]:
            if c != a:
                e.append((c, a)); l.append(4); w.append(M[a, c])
    ids = [MA(normalize_text(unicodedata.normalize("NFC", h[1])))[0][:LEN_GT] for h in hs]
    return {"gt": [h[1] for h in hs], "ids": ids, "xg": X, "e": np.array(e, np.int32).reshape(-1, 2), "l": np.array(l, np.int8), "w": np.array(w, np.float32),
            "yg": None if ref is None else np.array([rouge_l(t, tach(ref)) for t in T], np.float32)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--hyps", nargs="+", required=True, help="beam file first, then sample files")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    MA = nap("base", "")
    P = pickle.load(open(f"data/graph/{a.pack}.pkl", "rb"))
    vt = {str(x): n for n, x in enumerate(P["id"])}
    hs = [[] for _ in vt]
    for f in a.hyps:
        d = pickle.load(open(f, "rb"))
        for x, h in zip(d["article_id"], d["hs"]):
            hs[vt[str(x)]] += h
    v = pd.read_csv(f"data/split/{a.split}.csv", usecols=["article_id", "content"] + (["summary"] if a.split != "test" else []))
    assert v.article_id.astype(str).tolist() == [str(x) for x in P["id"]]
    ref = v.summary.tolist() if a.split != "test" else [None] * len(v)
    with Pool(a.jobs) as p:
        ra = p.map(mot, [(b, don(h), c, r) for b, h, c, r in zip(P["bai"], hs, v.content, ref)], chunksize=40)
    pickle.dump(ra, open(f"data/graph/{a.pack}.{a.tag}.gt.pkl", "wb"), protocol=5)
    co = [r for r in ra if r]
    print(f"{a.pack}.{a.tag}.gt | {len(co)} articles, {np.mean([len(r['gt']) for r in co]):.1f} hypotheses, {np.mean([len(r['l']) for r in co]):.0f} edges"
          + ("" if a.split == "test" else f" | R-L mean {np.mean([r['yg'].mean() for r in co]):.4f} best {np.mean([r['yg'].max() for r in co]):.4f}") + f" | {time.time() - t0:.0f} s", flush=True)
