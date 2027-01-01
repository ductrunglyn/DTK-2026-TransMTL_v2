"""Builds the two-task OntoKG: keyphrase candidates with concept evidence and sentence nodes.

    python -m OntoKG.build_two_task                       data/graph/two_task.pkl
    python -m OntoKG.build_two_task --concepts frequent   control: equally many frequent phrases instead of concepts, candidates ranked without the hierarchy
"""
import argparse
import collections
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from OntoKG.concept_ontology import CAU_KN, KN, L, NG, KhaiNiem
from OntoKG.keyphrase_graph import COT, tach
from OntoKG.sentence_nodes import CAU, dac_trung_cau, rouge_l, tach_cau, vec

COT_TK = COT + KN + NG
DV = ["la_cau", "la_dau", "la_cuoi", "ty_le_cau"]
COT_CAU = CAU + CAU_KN + DV
CAU_TOI_DA = 60


def pho_bien(tu):
    def thay(ix, con):
        c = collections.Counter()
        for i in ix[::3]:
            t = tu[i][:500]
            c.update({t[a:a + n] for a in range(len(t)) for n in range(1, L + 1) if a + n <= len(t)})
        can, lay = collections.Counter(map(len, con)), collections.defaultdict(list)
        for p, _ in c.most_common():
            if p not in con and len(lay[len(p)]) < can[len(p)]:
                lay[len(p)].append(p)
        so = sorted(con.values())
        return {p: so[len(so) // 2] for v in lay.values() for p in v}
    return thay


def don_vi(cs):
    return [(c, j, 0, 1.0) for j, c in enumerate(cs[:CAU_TOI_DA])]


def mot(z):
    tap, i = z
    ks, ng, x = UV[tap][i]
    b, kn = G.bai(tap, i), K.bai(G, tap, i)
    moi = kn.de_xuat(set(ks), CAY)
    x = np.concatenate([x, np.array([b.dac_trung(k) for k in moi], np.float32).reshape(-1, len(COT))])
    ks = list(ks) + moi
    f = np.array([kn.dac_trung(k) for k in ks], np.float32).reshape(-1, len(KN) + len(NG))
    ng = np.concatenate([ng, np.full(len(moi), 16, ng.dtype)])
    dv = don_vi(tach_cau(G.noi_dung[tap][i]))
    T, c = dac_trung_cau(G, TT, tap, i, [d[0] for d in dv])
    for r, d in zip(c, dv):
        r[0], r[13] = d[1], len(dv) and dv[-1][1] + 1 - d[1]
        r[2] = dv[-1][1] + 1; r[1] = d[1] / r[2]
    c = np.concatenate([c, kn.cau(T), np.array([[d[2] == 0, d[2] == 1, d[2] == 2, d[3]] for d in dv], np.float32).reshape(-1, 4)], 1)
    y = None
    if tap != "test":
        r = tach(TOM[tap][i]); y = np.array([rouge_l(t, r) for t in T], np.float32)
    return (ks, ng, np.concatenate([x, f], 1)), ([d[0] for d in dv], np.array([d[1] for d in dv], np.int16), c, y)


def gop(lam):
    global LAM
    LAM = lam
    with Pool(6) as p:
        return p.map(_goi, range(6), chunksize=1)


def _goi(f):
    return LAM(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--concepts", choices=["induced", "frequent"], default="induced")
    ap.add_argument("--out", default="data/graph/two_task.pkl")
    ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    t0, CAY = time.time(), a.concepts == "induced"
    d = pickle.load(open(a.graph, "rb")); G, UV = d["graph"], d["ung_vien"]
    TOM = {t: pd.read_csv(f"data/split/{t}.csv", usecols=["summary"]).summary.fillna("").astype(str).tolist() for t in ("train", "val")}
    K = KhaiNiem(G, TOM["train"], pho_bien(G.tu["train"]) if a.concepts == "frequent" else None, gop)
    TT = [vec(tach(x), G.idf, G.idf_la) for x in TOM["train"]]
    print(f"concepts {len(K.phan[-1].con)} | {time.time() - t0:.0f} s", flush=True)
    ra = {}
    for tap in ("val", "test", "train"):
        with Pool(a.jobs) as p:
            ra[tap] = p.map(mot, [(tap, i) for i in range(len(G.noi_dung[tap]))], chunksize=40)
        print(f"{tap}: phrases {np.mean([len(r[0][0]) for r in ra[tap]]):.1f}, units {np.mean([len(r[1][0]) for r in ra[tap]]):.1f} | {time.time() - t0:.0f} s", flush=True)
    pickle.dump({"khai_niem": K, "tu_khoa": {t: [r[0] for r in v] for t, v in ra.items()}, "cau": {t: [r[1] for r in v] for t, v in ra.items()},
                 "cot_tk": COT_TK, "cot_cau": COT_CAU}, open(a.out, "wb"), protocol=5)
