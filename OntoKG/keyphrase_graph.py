"""Keyphrase knowledge graph of the training articles.

Statistics seen by a training article come from the four folds that do not contain it; val and test articles
see the whole training split. The labels of val and test are never read.
"""
import collections
import math
import os
import pickle
import re
import unicodedata

import numpy as np
import pandas as pd

from transmtl.preprocessing import parse_keywords_field

TU = re.compile(r"\w+", re.UNICODE)
FOLDS = 5
LAN_CAN = 20
MAX_LEN = 8
NER = {"PER": 0, "LOC": 1, "ORG": 2, "MISC": 3}
VAN_BAN = ["so_tu", "co_trong_bai", "log_so_lan", "vi_tri_dau", "loai_ner", "thu_tu_ner", "viet_hoa", "idf", "log_do_dai_bai", "so_ner"]
LANG_GIENG = ["phieu", "so_bai", "giong_nhat", "hang", "giong_nhat_bai"]
DO_THI = ["ty_le_tk", "log_tan_suat", "log_so_bai_chua", "di_cung_max", "di_cung_tong", "bac"]
COT = VAN_BAN + LANG_GIENG + DO_THI


def khoa(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).replace("_", " ").lower().split())


def tach(s):
    return tuple(TU.findall(unicodedata.normalize("NFC", str(s)).lower()))


class ThongKe:
    def __init__(self, ix, vang, bai):
        self.df = collections.Counter(k for i in ix for k in vang[i])
        biet = {k for k, n in self.df.items() if n >= 2}
        self.bai = collections.Counter(k for i in ix for k in bai[i] if k in biet)
        self.ca = collections.Counter(k for i in ix for k in vang[i] if k in biet and k in bai[i])
        self.co = collections.defaultdict(collections.Counter)
        for i in ix:
            g = [k for k in vang[i] if k in biet]
            for a in g:
                for b in g:
                    if a != b:
                        self.co[a][b] += 1

    def ty_le(self, k):
        return self.ca[k] / (self.bai[k] + 5.0) if self.df[k] >= 2 else 0.0


class DoThiTuKhoa:
    def __init__(self, split_dir="data/split", entities="data/graph/entities.pkl", seed=0):
        tr = pd.read_csv(os.path.join(split_dir, "train.csv"), usecols=["article_id", "content", "cleaned_keywords"])
        self.vang = [{khoa(x) for x in parse_keywords_field(v)} - {""} for v in tr.cleaned_keywords]
        self.mat = collections.defaultdict(collections.Counter)
        for v in tr.cleaned_keywords:
            for x in parse_keywords_field(v):
                self.mat[khoa(x)][" ".join(str(x).split())] += 1
        self.mat = {k: c.most_common(1)[0][0] for k, c in self.mat.items()}
        self.ids = {"train": tr.article_id.astype(str).tolist()}
        self.noi_dung = {"train": tr.content.fillna("").astype(str).tolist()}
        for t in ("val", "test"):
            d = pd.read_csv(os.path.join(split_dir, f"{t}.csv"), usecols=["article_id", "content"])
            self.ids[t] = d.article_id.astype(str).tolist()
            self.noi_dung[t] = d.content.fillna("").astype(str).tolist()
        self.ner = pickle.load(open(entities, "rb"))
        self.fold = np.random.RandomState(seed).permutation(len(tr)) % FOLDS
        dem = collections.Counter(k for g in self.vang for k in g)
        self.tu_vung = {tach(k): k for k in sorted(dem, reverse=True) if dem[k] >= 2 and tach(k)}
        self.tu = {t: [tach(c) for c in cs] for t, cs in self.noi_dung.items()}
        self.khop = [self._khop(x) for x in self.tu["train"]]
        self.tk = [ThongKe(np.where(self.fold != f)[0], self.vang, self.khop) for f in range(FOLDS)]
        self.tk.append(ThongKe(range(len(tr)), self.vang, self.khop))
        df = collections.Counter(w for x in self.tu["train"] for w in set(x))
        self.idf = {w: math.log(len(tr) / n) for w, n in df.items()}
        self.idf_la = math.log(len(tr))
        self.onto = None

    def _khop(self, tu):
        ra = collections.Counter()
        for i in range(len(tu)):
            for n in range(1, MAX_LEN + 1):
                k = self.tu_vung.get(tu[i:i + n])
                if k:
                    ra[k] += 1
        return ra

    def lang_gieng(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(analyzer=lambda t: t[:600], min_df=3, max_df=0.3, sublinear_tf=True, dtype=np.float32)
        A = v.fit_transform(self.tu["train"])
        self.gan = {}
        for t in ("train", "val", "test"):
            B = A if t == "train" else v.transform(self.tu[t])
            ra = []
            for z in range(0, B.shape[0], 500):
                Q = (B[z:z + 500] @ A.T).toarray()
                if t == "train":
                    Q[self.fold[z:z + 500][:, None] == self.fold[None, :]] = 0
                ix = np.argpartition(-Q, LAN_CAN, 1)[:, :LAN_CAN]
                s = np.take_along_axis(Q, ix, 1)
                o = np.argsort(-s, 1)
                ra += list(zip(np.take_along_axis(ix, o, 1), np.take_along_axis(s, o, 1)))
            self.gan[t] = ra
        if any((self.fold[ix[s > 0]] == self.fold[i]).any() for i, (ix, s) in enumerate(self.gan["train"])):
            raise AssertionError("a training article sees its own fold")

    def bai(self, tap, i):
        return Bai(self, tap, i)


class Bai:
    def __init__(self, g, tap, i):
        self.g, self.st = g, g.tk[g.fold[i] if tap == "train" else FOLDS]
        self.tu = g.tu[tap][i]
        self.txt = " " + " ".join(self.tu) + " "
        khop = g.khop[i] if tap == "train" else g._khop(self.tu)
        self.khop = {k: n for k, n in khop.items() if self.st.df[k] >= 2}
        self.ner = {}
        for p, (s, l) in enumerate(g.ner[g.ids[tap][i]]):
            if tach(s):
                self.ner.setdefault(khoa(s), (NER.get(l, 3), p, s))
        self.phieu, self.so_bai, self.gn = collections.Counter(), collections.Counter(), {}
        ix, s = g.gan[tap][i]
        for j, q in zip(ix, s):
            if q > 0:
                for k in g.vang[j]:
                    self.phieu[k] += float(q); self.so_bai[k] += 1; self.gn[k] = max(self.gn.get(k, 0.0), float(q))
        self.tong = float(s.sum()) + 1e-9
        self.gn_bai = float(s[0])
        self.hang = {k: r for r, (k, _) in enumerate(sorted(self.phieu.items(), key=lambda x: (-x[1], x[0])))}
        noi = sorted((k for k in self.khop if self.st.ty_le(k) >= 0.05),
                     key=lambda k: (-self.st.ty_le(k) * math.log1p(self.khop[k]), k))[:15]
        self.noi = noi
        self.cm, self.ct = collections.Counter(), collections.Counter()
        for a in noi[:5]:
            if self.st.df[a] >= 3:
                for k, v in self.st.co[a].items():
                    x = v / self.st.df[a]
                    self.cm[k] = max(self.cm[k], x); self.ct[k] += x
        self.onto = g.onto.bai(self, tap, i) if g.onto else None

    def ung_vien(self):
        ra = collections.defaultdict(int)
        for k, (_, p, _) in self.ner.items():
            if p < 40 and len(k.split()) <= 10:
                ra[k] |= 1
        for k in sorted(self.phieu, key=lambda k: (-self.phieu[k], k))[:15]:
            ra[k] |= 2
        for k in self.noi:
            ra[k] |= 4
        for k in sorted(self.cm, key=lambda k: (-self.cm[k], k))[:10]:
            ra[k] |= 4
        if self.onto:
            for k in self.onto.ung_vien():
                ra[k] |= 8
        return dict(ra)

    def dac_trung(self, k):
        t = tach(k)
        s = " " + " ".join(t) + " "
        p = self.txt.find(s) if t else -1
        n = self.txt.count(s) if p >= 0 else 0
        ner = self.ner.get(k)
        mat = ner[2] if ner else ""
        st = self.st
        x = [len(t), float(p >= 0), math.log1p(n), p / len(self.txt) if p >= 0 else 1.0, ner[0] if ner else -1,
                ner[1] if ner else 99, float(np.mean([w[:1].isupper() for w in mat.split()])) if mat else -1.0,
                float(np.mean([self.g.idf.get(w, self.g.idf_la) for w in t])) if t else 0.0, math.log1p(len(self.tu)), len(self.ner),
                self.phieu.get(k, 0.0) / self.tong, self.so_bai.get(k, 0), self.gn.get(k, 0.0), min(self.hang.get(k, 99), 99), self.gn_bai,
                st.ty_le(k), math.log1p(st.df[k]), math.log1p(st.bai[k]), self.cm.get(k, 0.0), self.ct.get(k, 0.0),
                math.log1p(len(st.co[k])) if k in st.co else 0.0]
        return x + self.onto.dac_trung(k) if self.onto else x
