"""One small graph per article: keyphrase, sentence, concept and similar-article nodes with typed, weighted edges.

    python -m OntoKG.pack_graph --split train
    python -m OntoKG.pack_graph --split val --beams Results_Score/du_doan/Baseline_seed42_beamtk_K8_val.pkl --tag Baseline_seed42
"""
import argparse
import math
import pickle
import time
from multiprocessing import Pool

import numpy as np

from OntoKG.concept_ontology import L, cum_kn
from OntoKG.keyphrase_graph import COT, FOLDS, khoa, tach

LEN_CUM = 10
KN_TOI_DA = 40
CAU_TOI_DA = 60
CANH = ["bai_tk", "tk_bai", "dong_xuat_hien", "cau_tk", "tk_cau", "tk_kn", "kn_tk", "cau_kn", "kn_cau", "ke_sau", "ke_truoc", "kn_cha", "kn_con"]
CT = {t: i for i, t in enumerate(CANH)}
DI_CUNG_MIN = 0.05


def mot(i):
    ks, ng, x = UV[i]
    cau, vt_cau, xc, yc = CAU[i]
    la = np.where(xc[:, COT_CAU.index("la_cau")] == 1)[0] if len(xc) else np.zeros(0, int)
    cau, xs = [cau[j] for j in la], xc[la][:, :-4]
    ys = None if yc is None else yc[la]
    kn = K.bai(G, TAP, i)
    s = kn.s
    if BEAM is not None:
        them = sorted(({khoa(c) for h in BEAM[i] for c in h[2]} - {""}) - set(ks))
        if them:
            b = G.bai(TAP, i)
            x = np.concatenate([x, np.array([b.dac_trung(k) + kn.dac_trung(k) for k in them], np.float32)])
            ks, ng = list(ks) + them, np.concatenate([ng, np.full(len(them), 32, ng.dtype)])
    nK, nS = len(ks), len(cau)
    T = [tach(c) for c in cau]
    tx = [" " + " ".join(t) + " " for t in T]
    tk = [tach(k) for k in ks]
    e, l, w = [], [], []

    def noi(a, b, t, v):
        e.append((a, b)); l.append(CT[t]); w.append(v)

    diem = {}
    ck = []
    for t in tk:
        c = s.cha(t); ck.append(c)
        if c:
            diem[c] = diem.get(c, 0.0) + 1.0
    cs = [{p for p in cum_kn(t, s.con) if len(p) > 1} for t in T]
    for c in cs:
        for p in c:
            diem[p] = diem.get(p, 0.0) + s.tk[p] + s.tt[p]
    kns = sorted(diem, key=lambda p: (-diem[p], p))[:KN_TOI_DA]
    vk = {p: nK + nS + n for n, p in enumerate(kns)}
    for n, c in enumerate(ck):
        if c in vk:
            noi(n, vk[c], "tk_kn", s.co_con[c]); noi(vk[c], n, "kn_tk", s.co_con[c])
    for n, c in enumerate(cs):
        for p in c:
            if p in vk:
                noi(nK + n, vk[p], "cau_kn", s.tt[p]); noi(vk[p], nK + n, "kn_cau", s.tt[p])
    for p in kns:
        c = s.cha(p)
        if c in vk:
            noi(vk[p], vk[c], "kn_cha", 1.0); noi(vk[c], vk[p], "kn_con", 1.0)
    for n, t in enumerate(tk):
        q = " " + " ".join(t) + " "
        for j, y in enumerate(tx):
            if t and q in y:
                noi(nK + j, n, "cau_tk", 1.0); noi(n, nK + j, "tk_cau", 1.0)
    for j in range(nS - 1):
        noi(nK + j, nK + j + 1, "ke_sau", 1.0); noi(nK + j + 1, nK + j, "ke_truoc", 1.0)
    vt = {k: n for n, k in enumerate(ks)}
    st = G.tk[G.fold[i] if TAP == "train" else FOLDS]
    ix, sm = G.gan[TAP][i]
    n0 = nK + nS + len(kns)
    for a, (j, q) in enumerate(zip(ix, sm)):
        if q > 0:
            for k in G.vang[j]:
                if k in vt:
                    noi(n0 + a, vt[k], "bai_tk", q); noi(vt[k], n0 + a, "tk_bai", q)
    for k, n in vt.items():
        if st.df[k] >= 3 and k in st.co:
            for b, v in st.co[k].items():
                if b in vt and v / st.df[k] >= DI_CUNG_MIN:
                    noi(n, vt[b], "dong_xuat_hien", v / st.df[k])
    d = kn.dem
    xk = np.array([[len(p), math.log1p(s.con[p]), s.tk[p], s.tt[p], s.co_con[p], math.log1p(d.get(p, 0))] for p in kns], np.float32).reshape(-1, 6)
    return {"ks": list(ks), "ng": ng, "xt": x.astype(np.float32),
            "cau": cau, "xs": xs.astype(np.float32), "ys": ys,
            "kn": [" ".join(p) for p in kns], "xk": xk,
            "gan": np.stack([sm, np.arange(len(sm)) / len(sm)], 1).astype(np.float32),
            "canh": np.array(e, np.int32).reshape(-1, 2), "loai": np.array(l, np.int8), "tr": np.array(w, np.float32)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--two-task", default="data/graph/two_task.pkl")
    ap.add_argument("--beams")
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    import os
    t0 = time.time()
    TAP = a.split
    G = pickle.load(open(a.graph, "rb"))["graph"]
    d = pickle.load(open(a.two_task, "rb"))
    K, UV, CAU, COT_CAU = d["khai_niem"], d["tu_khoa"][TAP], d["cau"][TAP], d["cot_cau"]
    BEAM = pickle.load(open(a.beams, "rb"))["hs"] if a.beams else None
    with Pool(a.jobs) as p:
        ra = p.map(mot, range(len(UV)), chunksize=40)
    ten = os.path.basename(a.two_task).replace("two_task", "goi")[:-4]
    out = f"data/graph/{ten}_{TAP}{'_' + a.tag if a.tag else ''}.pkl"
    pickle.dump({"id": G.ids[TAP], "bai": ra, "cot_tk": d["cot_tk"], "cot_cau": COT_CAU[:-4]}, open(out, "wb"), protocol=5)
    print(out, f"nodes {np.mean([len(r['ks']) for r in ra]):.0f} phrases, {np.mean([len(r['cau']) for r in ra]):.0f} sentences, {np.mean([len(r['kn']) for r in ra]):.0f} concepts, "
          f"{np.mean([len(r['loai']) for r in ra]):.0f} edges | {time.time() - t0:.0f} s", flush=True)
