"""Wikidata layer of the keyphrase graph: names of one entity are merged, classes back off for rare entities,
relations propose related entities. Statistics follow the same folds as the keyphrase graph."""
import collections
import json
import math

import numpy as np

from OntoKG.keyphrase_graph import FOLDS, MAX_LEN, khoa, tach

ONTO = ["co_thuc_the", "tt_ty_le", "tt_log_tan_suat", "tt_phieu", "tt_log_so_lan", "dang_chuan", "lop_ty_le", "qh_max", "qh_tong"]
BO_LOP = {"Q4167410", "Q13406463", "Q4167836", "Q202444", "Q101352", "Q12308941", "Q11879590", "Q3409032", "Q21199", "Q577", "Q14795564"}
NGUOI = "Q5"


class Onto:
    def __init__(self, path, g):
        d = json.load(open(path, encoding="utf-8"))
        qh = {k: [tuple(x) for x in v] for k, v in d["quan_he"].items()}
        ner = collections.defaultdict(collections.Counter)
        bai_ner = collections.Counter()
        for i in g.ids["train"]:
            for s, l in g.ner[i]:
                ner[khoa(s)][l] += 1
            for k in {khoa(s) for s, _ in g.ner[i]}:
                bai_ner[k] += 1
        gop = collections.defaultdict(dict)
        for ten, ds in d["ten"].items():
            for q, n in ds:
                gop[khoa(ten)][q] = max(gop[khoa(ten)].get(q, 0), n)
        self.q = {}
        for k, ds in gop.items():
            if not any(ch.isalpha() for ch in k) or not tach(k):
                continue
            l = ner[k].most_common(1)[0][0] if ner.get(k) else None
            for q, n in sorted(ds.items(), key=lambda x: (-x[1], x[0])):
                lop = {o for p, o in qh.get(q, ()) if p == "P31"}
                if lop & BO_LOP or (l == "PER" and lop and NGUOI not in lop) or (l in ("LOC", "ORG") and NGUOI in lop):
                    continue
                self.q[k] = q
                break
        self.qh = {q: [(p, o) for p, o in v if p not in ("P31", "P279", "P1889")] for q, v in qh.items()}
        self.lop = {q: tuple(sorted(o for p, o in v if p == ("P106" if (("P31", NGUOI) in v) else "P31")))[:4] for q, v in qh.items()}
        self.ten_ner = {k for k in self.q if bai_ner[k] >= 3}
        self.theo_tu = {tach(k): k for k in self.q}
        self.g = g
        self.khop = [self._khop(t) for t in g.tu["train"]]
        self.tk = [self._thong_ke(f) for f in range(FOLDS + 1)]
        self.dung = [{k for k in self.q if k in self.ten_ner or g.tk[f].df[k] >= 2} for f in range(FOLDS + 1)]

    def _khop(self, tu):
        ra = collections.Counter()
        for i in range(len(tu)):
            for n in range(1, MAX_LEN + 1):
                k = self.theo_tu.get(tu[i:i + n])
                if k:
                    ra[k] += 1
        return ra

    def _thuc_the(self, khop, dung):
        ra = collections.Counter()
        for k, n in khop.items():
            if k in dung:
                ra[self.q[k]] += n
        return ra

    def _thong_ke(self, f):
        g = self.g
        dung = {k for k in self.q if k in self.ten_ner or g.tk[f].df[k] >= 2}
        ix = [i for i in range(len(g.vang)) if f == FOLDS or g.fold[i] != f]
        df, bai, ca, dang = collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
        lb, lc, rb, rc = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        for i in ix:
            tt = self._thuc_the(self.khop[i], dung)
            vg = set()
            for k in g.vang[i]:
                if k in dung:
                    q = self.q[k]; vg.add(q); dang[q][k] += 1
            for q in vg:
                df[q] += 1
            for q in tt:
                bai[q] += 1; h = q in vg; ca[q] += h
                for l in self.lop.get(q, ()):
                    lb[l] += 1; lc[l] += h
            for q in [q for q, _ in tt.most_common(8)]:
                for p, o in self.qh.get(q, ()):
                    if o not in tt:
                        rb[p] += 1; rb[(q, p, o)] += 1
                        if o in vg:
                            rc[p] += 1; rc[(q, p, o)] += 1
        return {"df": df, "bai": bai, "ca": ca, "dang": {q: c.most_common(1)[0][0] for q, c in dang.items() if sum(c.values()) >= 2},
                "lb": lb, "lc": lc, "rb": rb, "rc": rc}

    def bai(self, b, tap, i):
        return BaiOnto(self, b, tap, i)


class BaiOnto:
    def __init__(self, o, b, tap, i):
        f = o.g.fold[i] if tap == "train" else FOLDS
        self.o, self.s, self.dung = o, o.tk[f], o.dung[f]
        khop = o.khop[i] if tap == "train" else o._khop(b.tu)
        self.tt = o._thuc_the(khop, self.dung)
        self.phieu = collections.Counter()
        for k, v in b.phieu.items():
            if k in self.dung:
                self.phieu[o.q[k]] += v / b.tong
        self.rm, self.rt = collections.Counter(), collections.Counter()
        for q, _ in self.tt.most_common(8):
            for p, x in o.qh.get(q, ()):
                if x in self.tt or x not in self.s["dang"]:
                    continue
                nen = self.s["rc"][p] / (self.s["rb"][p] + 20.0)
                v = (self.s["rc"][(q, p, x)] + 5 * nen) / (self.s["rb"][(q, p, x)] + 5.0)
                self.rm[x] = max(self.rm[x], v); self.rt[x] += v

    def lop(self, q):
        v = [self.s["lc"][l] / (self.s["lb"][l] + 20.0) for l in self.o.lop.get(q, ())]
        return max(v) if v else 0.0

    def ung_vien(self):
        ra = set()
        for q in sorted(self.tt, key=lambda q: (-self.s["ca"][q] / (self.s["bai"][q] + 5.0) * math.log1p(self.tt[q]), q))[:12]:
            if q in self.s["dang"]:
                ra.add(self.s["dang"][q])
        for q in sorted(self.rm, key=lambda q: (-self.rm[q], q))[:8]:
            ra.add(self.s["dang"][q])
        return ra

    def dac_trung(self, k):
        q = self.o.q.get(k) if k in self.dung else None
        if q is None:
            return [0.0] * len(ONTO)
        s = self.s
        return [1.0, s["ca"][q] / (s["bai"][q] + 5.0), math.log1p(s["df"][q]), self.phieu.get(q, 0.0), math.log1p(self.tt.get(q, 0)),
                1.0 if s["dang"].get(q) == k else (0.5 if q not in s["dang"] else 0.0), self.lop(q), self.rm.get(q, 0.0), self.rt.get(q, 0.0)]

    def canh(self, ks):
        q = {k: self.o.q[k] for k in ks if k in self.dung}
        vt = collections.defaultdict(list)
        for n, k in enumerate(ks):
            if k in q:
                vt[q[k]].append(n)
        ra = []
        for x, ns in vt.items():
            ra += [(a, b, 0) for a in ns for b in ns if a != b]
            for _, y in self.o.qh.get(x, ()):
                if y != x and y in vt:
                    ra += [z for a in ns for b in vt[y] for z in ((a, b, 1), (b, a, 2))]
        return ra
