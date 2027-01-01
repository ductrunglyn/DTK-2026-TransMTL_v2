"""Summary selection: generated hypotheses and graph sentences compete under one linear score.

Each candidate is described by the evidence of the OntoKG scorer for both tasks (value of the sentences it draws on,
keyphrase probability mass it covers), its agreement with the other candidates, model log-probability, length, and
whether it names something absent from the article. The weights are a ridge fit of the within-article ROUGE-L on
validation and are read back for test.

    python -m transmtl.select_summary --tag Baseline_seed42 --run full --pack goi_n4 --split val
"""
import argparse
import json
import pickle
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import paths
from OntoKG.keyphrase_graph import tach
from OntoKG.sentence_nodes import nf, rouge_l

TU = re.compile(r"\w+|[^\w\s]")
SO = re.compile(r"\d+(?:[.,]\d+)*")
SO_CAU = 5
COT = ["gia_tri_cau", "dong_thuan", "trich", "logp", "ngoai_bai", "dai", "lech_dai", "tk_tong", "tk_phu", "tk_mat_do", "gia_tri_gt"]
NHOM = {"cau": ["gia_tri_cau"], "tu_khoa": ["tk_tong", "tk_phu", "tk_mat_do"], "do_thi": ["gia_tri_cau", "tk_tong", "tk_phu", "tk_mat_do", "gia_tri_gt"]}


def ten_rieng(t):
    ra, ch, dau = set(), [], True
    for w in TU.findall(nf(t)) + ["."]:
        if w[0].isupper():
            ch.append((w, dau)); dau = False
        else:
            if ch and ch[0][1]:
                ch = ch[1:] if len(ch) == 1 or not ch[0][0].isupper() else ch
            if ch:
                ra.add(" ".join(tach(" ".join(x for x, _ in ch))))
            ch, dau = [], w in '.!?:"“”-–'
    return {x for x in ra if len(x) > 1}


def ngoai_bai(t, noi_dung):
    c = nf(noi_dung)
    cc, so = " " + " ".join(tach(c)) + " ", set(SO.findall(c))
    for x in ten_rieng(t):
        if f" {x} " not in cc and f" {' '.join(x.split()[1:]) or x} " not in cc:
            return True
    return any(x not in so for x in SO.findall(nf(t)))


def mot(z):
    cau, diem, nut, hs, noi_dung, ref, gt = z
    diem = np.asarray(diem)
    T = [tach(c) for c in cau]
    top = np.argsort(-diem)[:SO_CAU] if len(diem) else np.zeros(0, int)
    uv = [h[2] for h in hs] + [cau[j] for j in top]
    t = [tach(x) for x in uv]
    n, k = len(uv), len(hs)
    X = np.zeros((n, len(COT)))
    for a in range(k):
        m = np.array([rouge_l(t[a], v) for v in T]) ** 2 if T else np.zeros(1)
        X[a, 0] = float(m @ diem) / m.sum() if len(T) and m.sum() > 0 else 0.0
    X[k:, 0] = diem[top]
    M = np.array([[rouge_l(x, y) for y in t] for x in t])
    X[:, 1] = (M.sum(1) - 1) / max(n - 1, 1)
    X[k:, 2] = 1
    lp = np.array([h[0] for h in hs])
    X[:k, 3] = lp - lp.max(); X[:k, 4] = [ngoai_bai(x, noi_dung) for x in uv[:k]]
    tk = [(" " + " ".join(tach(c)) + " ", p) for c, p in nut.items() if p > 0.03 and tach(c)]
    tong = sum(p for _, p in tk) + 1e-6
    for a, x in enumerate(t):
        s = " " + " ".join(x) + " "
        q = sum(p for c, p in tk if c in s)
        X[a, 5:10] = len(x), abs(len(x) - 28), q, q / tong, q / max(len(x), 1)
    if gt is not None and len(gt):
        X[:k, 10], X[k:, 10] = gt, gt.mean()
    return uv, X, None if ref is None else np.array([rouge_l(x, tach(ref)) for x in t])


def ung_vien(cau, diem, nut, hs, noi_dung, ref=None, jobs=12, gt=None):
    with Pool(jobs) as p:
        return p.map(mot, list(zip(cau, diem, nut, hs, noi_dung, ref if ref is not None else [None] * len(hs), gt if gt is not None else [None] * len(hs))), chunksize=40)


class TuyenTinh:
    """Ridge on within-article centred, standardised columns."""

    def __init__(self, bo=(), chi_sinh=False, lam=10.0):
        self.cot = [i for i, c in enumerate(COT) if c not in bo and not (chi_sinh and c == "trich")]
        self.chi_sinh, self.lam = chi_sinh, lam

    def loc(self, u):
        return np.where(u[1][:, 2] == 0)[0] if self.chi_sinh else np.arange(len(u[0]))

    def khop(self, U):
        A, y = [], []
        for u in U:
            k = self.loc(u); x = u[1][k][:, self.cot]
            A.append(x - x.mean(0)); y.append(u[2][k] - u[2][k].mean())
        A, y = np.concatenate(A), np.concatenate(y)
        self.s = A.std(0) + 1e-9; A = A / self.s
        self.w = np.linalg.solve(A.T @ A + self.lam * np.eye(A.shape[1]), A.T @ y)
        return self

    def chon(self, U):
        return np.array([(k := self.loc(u))[int(np.argmax(u[1][k][:, self.cot] / self.s @ self.w))] for u in U])


def diem_cheo(U, **kw):
    """Two-fold cross-fitted ROUGE-L of the selection on validation, per article."""
    nua = np.random.RandomState(1).permutation(len(U)) % 2
    r = np.zeros(len(U)); j = np.zeros(len(U), int)
    for h in (0, 1):
        ix = np.where(nua == h)[0]
        j[ix] = TuyenTinh(**kw).khop([U[i] for i in np.where(nua != h)[0]]).chon([U[i] for i in ix])
        r[ix] = [U[i][2][j[i]] for i in ix]
    return r, j


def gia_thuyet(tag, pack, split, hyps=""):
    """Hypotheses of the base model: the beams, or all distinct ones of a hypothesis-node file."""
    if hyps:
        return [[(float(x[0]), 0.0, t) for x, t in zip(g["xg"], g["gt"])] for g in pickle.load(open(f"data/graph/{pack}_{split}_{tag}.{hyps}.gt.pkl", "rb"))]
    return pickle.load(open(f"{paths.RUNS_DIR}/du_doan/{tag}_beamtt_K8_{split}.pkl", "rb"))["hs"]


def nap(tag, run, pack, split, jobs=12, hyps="", doc=""):
    dd = f"{paths.RUNS_DIR}/du_doan"
    P = pickle.load(open(f"data/graph/{pack}_{split}_{tag}.pkl", "rb"))
    d = pickle.load(open(f"{dd}/{tag}_two_{run}_{split}.pkl", "rb"))
    if doc:
        q = pickle.load(open(f"{dd}/{tag}_{doc}_{run}_{split}.pkl", "rb")); assert [str(i) for i in q["article_id"]] == [str(i) for i in d["article_id"]]
        d["diem_gt"] = q["diem_gt"]
    H = gia_thuyet(tag, pack, split, hyps)
    v = pd.read_csv(f"data/split/{split}.csv", usecols=["article_id", "content"] + (["summary"] if split == "val" else []))
    assert v.article_id.astype(str).tolist() == [str(i) for i in P["id"]]
    return P["id"], ung_vien([b["cau"] for b in P["bai"]], d["diem_cau"], d["diem_nut"], H, v.content.tolist(), v.summary.tolist() if split == "val" else None, jobs, d.get("diem_gt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--hyps", default="", help="tag of a hypothesis-node file; default: the beams")
    ap.add_argument("--reader", choices=["", "doc", "van_ban"], default="", help="hypothesis reader whose scores are used")
    ap.add_argument("--suffix", default="", help="appended to the names of the written files")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    ten = f"{paths.RUNS_DIR}/du_doan/{a.tag}_two_{a.run}"
    a.suffix = a.suffix or (f"_{a.reader}" if a.reader else "")
    ids, U = nap(a.tag, a.run, a.pack, a.split, a.jobs, a.hyps, a.reader)
    if a.split == "val":
        r = {c: diem_cheo(U, chi_sinh=c)[0].mean() for c in (False, True)}
        m = TuyenTinh(chi_sinh=bool(r[True] > r[False])).khop(U)
        json.dump({"chi_sinh": m.chi_sinh, "cot": [COT[i] for i in m.cot], "w": m.w.tolist(), "s": m.s.tolist(), "cheo": {str(k): float(v) for k, v in r.items()}}, open(f"{ten}_tomtat{a.suffix}.json", "w"))
        print(f"{a.tag} {a.run} | first hypothesis {np.mean([u[2][0] for u in U]):.4f} | cross-fitted: all candidates {r[False]:.4f}, hypotheses only {r[True]:.4f}")
    c = json.load(open(f"{ten}_tomtat{a.suffix}.json"))
    m = TuyenTinh(chi_sinh=c["chi_sinh"]); m.w, m.s = np.array(c["w"]), np.array(c["s"])
    j = diem_cheo(U, chi_sinh=m.chi_sinh)[1] if a.split == "val" else m.chon(U)
    trich = np.array([u[1][k, 2] for u, k in zip(U, j)]); loi = np.array([u[1][k, 4] for u, k in zip(U, j)])
    pickle.dump({"article_id": ids, "pred_sum": [u[0][k] for u, k in zip(U, j)], "sinh": [u[0][0] for u in U], "trich": trich.astype(bool)}, open(f"{ten}_{a.split}_tt{a.suffix}.pkl", "wb"))
    print(f"{a.split} | " + " ".join(f"{t} {w:+.4f}" for t, w in zip(c["cot"], c["w"])) + f" | extracted {trich.mean():.1%} | unsupported name/number {np.mean([u[1][0, 4] for u in U]):.1%} -> {loi.mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
