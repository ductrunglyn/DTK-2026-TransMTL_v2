"""Gate before any GPU training: gradient-boosted candidate scorers learned on TRAIN only, measured on VAL.

    python -m OntoKG.light_selector --seeds 42,41,43
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from OntoKG.keyphrase_graph import DO_THI, LANG_GIENG, VAN_BAN, khoa
from OntoKG.ontology import ONTO
from transmtl.preprocessing import parse_keywords_field

HE = {"M1 van ban": (1, VAN_BAN), "M2 + bai tuong tu": (3, VAN_BAN + LANG_GIENG), "do thi, khong bai tuong tu": (5, VAN_BAN + DO_THI),
      "M3 + do thi day du": (7, VAN_BAN + LANG_GIENG + DO_THI),
      "M4 + ontology": (15, VAN_BAN + LANG_GIENG + DO_THI + ONTO)}


def nhan(tap):
    d = pd.read_csv(f"data/split/{tap}.csv", usecols=["article_id", "cleaned_keywords"])
    return [{khoa(x) for x in parse_keywords_field(v)} - {""} for v in d.cleaned_keywords]


def f1(chon, vang):
    m = sum(len(a & b) for a, b in zip(chon, vang))
    return 2 * m / max(sum(map(len, chon)) + sum(map(len, vang)), 1)


def f1_nguong(q, y, d, tong, luoi):
    o = np.argsort(-q)
    cy, n = np.cumsum(y[o]), len(q)
    vt = [np.searchsorted(-q[o], -t, side="right") for t in luoi]
    f = [2 * (cy[v - 1] if v else 0) / (v + tong) for v in vt]
    j = int(np.argmax(f))
    return f[j], luoi[j]


def phieu(h, T=1.0, kieu=1):
    x = np.array([a[kieu] for a in h], float) / T
    w = np.exp(x - x.max()); w /= w.sum()
    s = {}
    for wi, (_, _, cs) in zip(w, h):
        for c in {khoa(c) for c in cs} - {""}:
            s[c] = s.get(c, 0.0) + wi
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--seeds", default="42,41,43")
    ap.add_argument("--shuffle-labels", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    D = pickle.load(open(a.graph, "rb"))
    G, U, cot = D["graph"], D["ung_vien"], D["cot"]
    vtr, vva = nhan("train"), nhan("val")
    if a.shuffle_labels:
        vtr = [vtr[i] for i in np.random.RandomState(0).permutation(len(vtr))]
    giu = set(np.random.RandomState(0).permutation(len(vtr))[:3000].tolist())
    tr = {k: np.concatenate(v) for k, v in {
        "x": [u[2] for u in U["train"]], "s": [u[1] for u in U["train"]],
        "y": [np.array([k in g for k in u[0]], bool) for u, g in zip(U["train"], vtr)],
        "d": [np.full(len(u[0]), i) for i, u in enumerate(U["train"])]}.items()}
    la_giu = np.isin(tr["d"], list(giu))
    luoi = np.arange(0.05, 0.9, 0.01)
    beam = {s: pickle.load(open(f"Results_Score/du_doan/Baseline_seed{s}_beamtk_K8_val.pkl", "rb"))["hs"] for s in a.seeds.split(",")}
    kq = {}
    bv = [G.bai("val", i) for i in range(len(vva))]
    dtb = {}
    for s, hs in beam.items():
        for i, h in enumerate(hs):
            for k in phieu(h):
                dtb.setdefault((i, k), None)
    kh = list(dtb)
    xb = np.array([bv[i].dac_trung(k) for i, k in kh], np.float32)
    print(f"features {time.time() - t0:.0f} s", flush=True)
    for ten, (che, ds) in HE.items():
        if not set(ds) <= set(cot):
            continue
        c = [cot.index(x) for x in ds]
        m = (tr["s"] & che) > 0
        M = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        h = m & ~la_giu
        M.fit(tr["x"][h][:, c], tr["y"][h])
        g = m & la_giu
        ftr, _ = f1_nguong(M.predict_proba(tr["x"][g][:, c])[:, 1], tr["y"][g], None, sum(len(vtr[i]) for i in giu), luoi)
        p = []
        xv = np.concatenate([u[2] for u in U["val"]]); sv = np.concatenate([u[1] for u in U["val"]])
        qv = M.predict_proba(xv[:, c])[:, 1]
        z = 0
        for u in U["val"]:
            n = len(u[0]); p.append({k: q for k, q, e in zip(u[0], qv[z:z + n], sv[z:z + n]) if e & che}); z += n
        yv = np.concatenate([[k in g for k in x] for x, g in zip(p, vva)]).astype(bool)
        fv, _ = f1_nguong(np.concatenate([list(x.values()) for x in p]), yv, None, sum(map(len, vva)), luoi)
        qb = dict(zip(kh, M.predict_proba(xb[:, c])[:, 1]))
        dong = {"train_giu_lai": round(ftr, 4), "val_khong_mo_hinh_sinh": round(fv, 4)}
        for s, hs in beam.items():
            tot = (0,)
            for T in (0.5, 1.0, 2.0):
                b = [phieu(h, T) for h in hs]
                hop = [(sb.get(k, 0.0), x[k] if k in x else qb[(i, k)], k in g)
                       for i, (sb, x, g) in enumerate(zip(b, p, vva)) for k in set(sb) | set(x)]
                hop = np.array(hop, float)
                for w in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                    f, t = f1_nguong((1 - w) * hop[:, 0] + w * hop[:, 1], hop[:, 2], None, sum(map(len, vva)), luoi)
                    tot = max(tot, (round(f, 4), T, w, round(float(t), 2)))
            dong[f"val_seed{s}"] = tot
        kq[ten] = dong
        print(ten, dong, f"| {time.time() - t0:.0f} s", flush=True)
    json.dump(kq, open("logs/light_selector" + ("_shuffled" if a.shuffle_labels else "") + ".json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
