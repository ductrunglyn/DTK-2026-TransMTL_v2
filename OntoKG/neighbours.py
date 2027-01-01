"""Similar training articles by 1-3-gram TF-IDF. Training articles are indexed with their title, summary and keyphrases;
queries are article contents only, and the vocabulary and IDF come from training contents. A training query only sees the folds that do not contain it.

    python -m OntoKG.neighbours --graph data/graph/keyphrase_graph.pkl --out data/graph/keyphrase_graph_n3.pkl
"""
import argparse
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from OntoKG.keyphrase_graph import COT, tach

LAN_CAN = 30
MU = 1.5
CAT = 2500


def gram(t):
    t = t[:CAT]
    return [" ".join(t[a:a + n]) for n in (1, 2, 3) for a in range(len(t) - n + 1)]


def tim(z):
    t, a, b = z
    Q = (TV[t][a:b] @ A.T).toarray()
    if t == "train":
        Q[G.fold[a:b][:, None] == G.fold[None, :]] = 0
    ix = np.argpartition(-Q, LAN_CAN, 1)[:, :LAN_CAN]
    s = np.take_along_axis(Q, ix, 1)
    o = np.argsort(-s, 1, kind="stable")
    return list(zip(np.take_along_axis(ix, o, 1), np.take_along_axis(s, o, 1) ** MU))


def mot(z):
    b = G.bai(*z); uv = b.ung_vien(); ks = sorted(uv)
    return ks, np.array([uv[k] for k in ks], np.int8), np.array([b.dac_trung(k) for k in ks], np.float32).reshape(-1, len(COT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--out", default="data/graph/keyphrase_graph_n3.pkl")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    G = pickle.load(open(a.graph, "rb"))["graph"]
    d = pd.read_csv("data/split/train.csv", usecols=["title", "summary"]).fillna("").astype(str)
    chi_muc = [tuple(w for k in sorted(g) for w in tach(k)) * 3 + tach(x) + tach(y) * 2 + t for g, x, y, t in zip(G.vang, d.title, d.summary, G.tu["train"])]
    v = TfidfVectorizer(analyzer=gram, min_df=3, max_df=0.3, sublinear_tf=True, dtype=np.float32)
    v.fit(G.tu["train"])
    A = v.transform(chi_muc)
    TV = {t: v.transform(G.tu[t]) for t in ("train", "val", "test")}
    print(f"index {A.shape} | {time.time() - t0:.0f} s", flush=True)
    ra = {}
    for t in TV:
        n = TV[t].shape[0]
        with Pool(8) as p:
            ra[t] = [y for x in p.map(tim, [(t, z, min(z + 250, n)) for z in range(0, n, 250)], chunksize=1) for y in x]
    G.gan = ra
    assert not any((G.fold[ix[s > 0]] == G.fold[i]).any() for i, (ix, s) in enumerate(G.gan["train"]))
    print(f"neighbours | {time.time() - t0:.0f} s", flush=True)
    uv = {}
    for t in TV:
        with Pool(a.jobs) as p:
            uv[t] = p.map(mot, [(t, i) for i in range(TV[t].shape[0])], chunksize=40)
    pickle.dump({"graph": G, "ung_vien": uv, "cot": list(COT)}, open(a.out, "wb"), protocol=5)
    print(f"{a.out} | {np.mean([len(u[0]) for u in uv['val']]):.1f} candidates/article | {time.time() - t0:.0f} s", flush=True)
