"""Concept ontology induced from the training keyphrases.

Vietnamese noun phrases are head-initial, so a prefix shared by at least MIN_CON distinct keyphrases is a broader
concept of them. Each concept carries two rates learned on training articles: how often it yields a keyphrase and how
often it is mentioned in the reference summary. Rates follow the folds of the keyphrase graph.
"""
import collections
import math

import numpy as np

from OntoKG.keyphrase_graph import FOLDS, tach

L = 7
L_CAU = 5
MIN_CON = 3
UNG_VIEN = 25
KN = ["cha_dai", "cha_so_con", "cha_ty_le", "ong_ty_le", "so_con", "cuoi_ty_le", "la_kn_trong_bai"]
NG = ["n_trong_bai", "phai_mo", "trai_mo", "df_ngram", "o_dau_bai", "so_tu_sau"]
CAU_KN = ["kn_so", "kn_tk_tong", "kn_tk_max", "kn_tt_tong", "kn_tt_max", "kn_tt_lap", "kn_lap", "kn_don_max"]


def cum_kn(tu, con, l=L_CAU):
    return {tu[a:a + n] for a in range(len(tu)) for n in range(1, l + 1) if a + n <= len(tu) and tu[a:a + n] in con}


class Phan:
    def __init__(self, ix, vang, tu, tom_tat, thay=None):
        con = collections.defaultdict(set)
        for i in ix:
            for t in vang[i]:
                for n in range(1, min(len(t), L) + 1):
                    con[t[:n]].add(t)
        self.con = {p: len(s) for p, s in con.items() if len(s) >= MIN_CON}
        if thay is not None:
            self.con = thay(ix, self.con)
        bai, tk, tt, cb, cc, ca = (collections.Counter() for _ in range(6))
        for i in ix:
            co = cum_kn(tu[i], self.con, L)
            bai.update(co); tt.update(co & cum_kn(tom_tat[i], self.con, L))
            tx = " " + " ".join(tu[i]) + " "
            vg = [t for t in vang[i] if t and f" {' '.join(t)} " in tx]
            tk.update({t[:n] for t in vg for n in range(1, min(len(t), L) + 1) if t[:n] in self.con})
            ca.update({t[:n] for t in vg for n in range(1, min(len(t), L + 1)) if t[:n] in self.con})
            cb.update(set(tu[i])); cc.update({t[-1] for t in vg})
        self.tk = {p: tk[p] / (bai[p] + 20) for p in self.con}
        self.tt = {p: tt[p] / (bai[p] + 20) for p in self.con}
        self.co_con = {p: ca[p] / (bai[p] + 20) for p in self.con}
        self.cuoi = {w: cc[w] / (n + 20) for w, n in cb.items()}

    def cha(self, t):
        for n in range(min(len(t) - 1, L), 0, -1):
            if t[:n] in self.con:
                return t[:n]
        return ()


class BaiKN:
    def __init__(self, s, df, tu):
        self.s, self.df, n0 = s, df, len(tu)
        self.dem, self.vt = collections.Counter(), {}
        self.ph, self.tr = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
        for a in range(min(n0, 1200)):
            for n in range(1, L + 1):
                p = tu[a:a + n]
                if len(p) < n:
                    break
                self.dem[p] += 1; self.vt.setdefault(p, a)
                self.ph[p][tu[a + n] if a + n < n0 else "."] += 1
                self.tr[p][tu[a - 1] if a else "."] += 1

    def dac_trung(self, k):
        s, t = self.s, tach(k)
        c = s.cha(t); o = s.cha(c) if c else (); m = self.dem.get(t, 0)
        return [len(c), math.log1p(s.con.get(c, 0)), s.co_con.get(c, 0.0), s.co_con.get(o, 0.0), math.log1p(s.con.get(t, 0)),
                s.cuoi.get(t[-1], 0.0) if t else 0.0, float(t in s.con and m > 0),
                m, 1 - max(self.ph[t].values()) / m if m else -1.0, 1 - max(self.tr[t].values()) / m if m else -1.0,
                math.log1p(self.df.get(t, 0)), float(self.vt.get(t, 9999) < 60), len(self.ph[t]) if m else 0]

    def de_xuat(self, da_co, cay=True):
        s, moi = self.s, []
        for t, m in self.dem.items():
            if len(t) < 2 or not (m >= 2 or self.vt[t] < 60) or t[-1].isdigit() or len(t[-1]) < 2 or " ".join(t) in da_co:
                continue
            if m >= 2 and max(self.ph[t].values()) == m:
                continue
            c = s.cha(t)
            if (not cay or c and s.co_con[c] > 0.01) and s.cuoi.get(t[-1], 0.0) > 0.003:
                moi.append(((s.co_con[c] if cay else 1.0) * s.cuoi[t[-1]] * math.log1p(m) * (1.5 if self.vt[t] < 60 else 1.0), " ".join(t)))
        return [k for _, k in sorted(moi, key=lambda x: (-x[0], x[1]))[:UNG_VIEN]]

    def cau(self, T):
        s, o = self.s, []
        nh = [cum_kn(t, s.con) for t in T]
        d = collections.Counter(p for x in nh for p in x)
        for x in nh:
            y = [p for p in x if len(p) > 1]
            a, b = [s.tk[p] for p in y] or [0.0], [s.tt[p] for p in y] or [0.0]
            o.append([len(y), sum(a), max(a), sum(b), max(b), sum(s.tt[p] * math.log1p(d[p]) for p in y),
                      sum(d[p] for p in y) / (len(y) + 1), max((s.tt[p] for p in x if len(p) == 1), default=0.0)])
        return np.array(o, np.float32).reshape(-1, len(CAU_KN))


class KhaiNiem:
    def __init__(self, g, tom_tat, thay=None, gop=None):
        vang = [[tach(k) for k in v] for v in g.vang]
        tt = [tach(x) for x in tom_tat]
        ds = [np.where(g.fold != f)[0] for f in range(FOLDS)] + [np.arange(len(vang))]
        lam = lambda f: Phan(ds[f], vang, g.tu["train"], tt, thay)
        self.phan = [lam(f) for f in range(FOLDS + 1)] if gop is None else gop(lam)
        df = collections.Counter()
        for tu in g.tu["train"]:
            df.update({tu[a:a + n] for a in range(min(len(tu), 400)) for n in (2, 3)})
        self.df = {k: v for k, v in df.items() if v >= 3}

    def bai(self, g, tap, i):
        return BaiKN(self.phan[g.fold[i] if tap == "train" else FOLDS], self.df, g.tu[tap][i])
