"""Sentence nodes of an article: splitting, statistics and ROUGE-L targets (training split only)."""
import html
import re
import unicodedata

import numpy as np

from OntoKG.keyphrase_graph import FOLDS, tach

TC = re.compile(r"(?<=[.!?…])[\"”’)]?\s+(?=\S)")
CAU = ["stt", "stt_td", "so_cau", "dai", "idf_tb", "giong_bai", "giong_dau", "trung_tam", "co_so", "ngoac_kep", "hoi", "viet_hoa", "dai_bai",
       "stt_nguoc", "giong_tt_max", "giong_tt_tb", "tu_tt", "giong_bai_lg", "ner_so", "ner_diem", "ner_max"]


def nf(t):
    return html.unescape(unicodedata.normalize("NFC", str(t)))


def tach_cau(t, it_nhat=5):
    ra = []
    for c in TC.split(nf(t)):
        c = c.strip()
        if not c:
            continue
        dau = next((x for x in c if x.isalnum()), "")
        if ra and (len(tach(ra[-1])) < it_nhat or not (dau.isupper() or dau.isdigit())):
            ra[-1] += " " + c
        else:
            ra.append(c)
    return ra


def lcs(a, b):
    m = {}
    for i, x in enumerate(b):
        m[x] = m.get(x, 0) | (1 << i)
    v = day = (1 << len(b)) - 1
    for x in a:
        u = v & m.get(x, 0); v = ((v + u) | (v - u)) & day
    return len(b) - bin(v).count("1")


def rouge_l(a, b):
    if not a or not b:
        return 0.0
    n = lcs(a, b)
    return 2 * n / (len(a) + len(b))


def vec(tu, idf, la):
    d = {}
    for w in tu:
        d[w] = d.get(w, 0) + 1
    v = {w: (1 + np.log(n)) * idf.get(w, la) for w, n in d.items()}
    z = np.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / z for w, x in v.items()}


def cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def dac_trung_cau(g, tt, tap, i, cs):
    idf, la = g.idf, g.idf_la
    T = [tach(c) for c in cs]; n = len(T)
    if not n:
        return T, np.zeros((0, len(CAU)), np.float32)
    V = [vec(t, idf, la) for t in T]; tat = [w for t in T for w in t]
    B, D = vec(tat, idf, la), vec([w for t in T[:3] for w in t], idf, la)
    tong = {}
    for v in V:
        for w, x in v.items():
            tong[w] = tong.get(w, 0.0) + x
    ix, s = g.gan[tap][i]
    lg = [(float(q), tt[j]) for j, q in zip(ix[:10], s[:10]) if q > 0]
    pt = {}
    for q, v in lg:
        for w, x in v.items():
            pt[w] = pt.get(w, 0.0) + q * x
    z = np.sqrt(sum(x * x for x in pt.values())) or 1.0
    pt = {w: x / z for w, x in pt.items()}
    st = g.tk[g.fold[i] if tap == "train" else FOLDS]
    ner = {" ".join(tach(a)) for a, _ in g.ner[g.ids[tap][i]]} - {""}
    o = []
    for j, (c, t, v) in enumerate(zip(cs, T, V)):
        x = " " + " ".join(t) + " "
        e = [st.ty_le(a) for a in ner if f" {a} " in x]
        r = [cos(v, y) for _, y in lg]
        o.append([j, j / n, n, len(t), np.mean([idf.get(w, la) for w in t]) if t else 0.0, cos(v, B), cos(v, D), (cos(v, tong) - 1) / n,
                  sum(w.isdigit() for w in t), any(q in c for q in '"“”'), "?" in c, np.mean([w[:1].isupper() for w in c.split()]) if c.split() else 0.0,
                  len(tat), n - j, max(r or [0.0]), np.mean(r) if r else 0.0, cos(v, pt), float(s[0]), len(e), sum(e), max(e or [0.0])])
    return T, np.array(o, np.float32)
