"""One scorer on the OntoKG for both tasks: keyphrase nodes and sentence nodes share the graph encoder.

    python -m transmtl.two_task_scorer --name Baseline_seed42 --variant full
"""
import argparse
import copy
import itertools
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from . import config as cfg
from . import paths, scoring
from .score_graph import CHUNG
from .train_scorer import ghep_tot
from .utils import load_checkpoint_state
from OntoKG.concept_ontology import CAU_KN, KN
from OntoKG.hypothesis_nodes import CANH_GT, COT_GT, LEN_GT
from OntoKG.keyphrase_graph import DO_THI, LANG_GIENG
from OntoKG.light_selector import khoa, nhan, phieu
from OntoKG.pack_graph import CANH, CT, LEN_CUM
from OntoKG.pack_tokens import LAN, MAX_LEN

LOAI = ["tu_khoa", "cau", "khai_niem", "bai"]
CANH_KN = [CT[t] for t in ("tk_kn", "kn_tk", "cau_kn", "kn_cau", "kn_cha", "kn_con")]
CANH_CHEO = [CT[t] for t in ("cau_tk", "tk_cau")]
BO_COT = {"no_onto": set(KN), "no_graph": {*KN, *LANG_GIENG, *DO_THI}}
BO_CAU = {"no_onto": set(CAU_KN), "no_graph": {*CAU_KN, "giong_tt_max", "giong_tt_tb", "tu_tt", "giong_bai_lg", "ner_diem", "ner_max"}}
BIEN_THE = ["full", "no_onto", "no_graph", "no_concept_nodes", "no_edges", "no_cross", "kp_only", "sum_only", "no_hyp_edges"]


def nen(x):
    return np.sign(x) * np.log1p(np.abs(x))


def cum_sinh(hs):
    return [{khoa(c) for h in x for c in h[2]} for x in hs]


class Kho:
    """sinh: phrases generated for each article; a variant never removes them, only the candidates its missing source proposed."""

    def __init__(self, path, bien_the, chuan=None, ma="base", gt=None, sinh=None):
        d = pickle.load(open(path + ".pkl", "rb"))
        self.id, self.bai, self.bt = d["id"], d["bai"], bien_the
        for b, t in zip(self.bai, pickle.load(open(f"{path}.{ma}.pkl", "rb"))):
            b.update(t)
        self.gt = pickle.load(open(gt, "rb")) if gt else None
        self.xt = [i for i, c in enumerate(d["cot_tk"]) if c not in BO_COT.get(bien_the, ())]
        self.xs = [i for i, c in enumerate(d["cot_cau"]) if c not in BO_CAU.get(bien_the, ())]
        if chuan is None:
            ix = np.random.RandomState(0).permutation(len(self.bai))[:5000]
            chuan = []
            for k, c in (("xt", self.xt), ("xs", self.xs), ("xk", None)):
                a = nen(np.concatenate([self.bai[i][k] for i in ix]))
                a = a if c is None else a[:, c]
                chuan.append((a.mean(0), a.std(0) + 1e-6))
            if gt:
                a = np.concatenate([g["xg"] for g in self.gt if g]); chuan.append((a.mean(0), a.std(0) + 1e-6))
        self.chuan = chuan
        bo = [] if bien_the not in ("no_onto", "no_concept_nodes") else CANH_KN
        bo = bo + (CANH_CHEO if bien_the == "no_cross" else []) + (list(range(len(CANH))) if bien_the in ("no_edges", "no_graph") else [])
        for i, b in enumerate(self.bai):
            for k, c, (m, s) in zip(("xt", "xs", "xk"), (self.xt, self.xs, None), chuan):
                a = nen(b[k])
                b[k] = np.clip(((a if c is None else a[:, c]) - m) / s, -5, 5).astype(np.float32)
            b["bo"] = (b["ng"] == 16) if bien_the == "no_onto" else (b["ng"] & 33) == 0 if bien_the == "no_graph" else np.zeros(len(b["ks"]), bool)
            if sinh and b["bo"].any():
                b["bo"] &= np.array([k not in sinh[i] for k in b["ks"]])
            giu = ~np.isin(b["loai"], bo)
            if b["bo"].any():
                x = np.concatenate([b["bo"], np.zeros(4000, bool)])
                giu &= ~(x[b["canh"][:, 0]] | x[b["canh"][:, 1]])
            b["canh"], b["loai"], b["tr"] = b["canh"][giu], b["loai"][giu], b["tr"][giu]
        for b, g in zip(self.bai, self.gt or []):
            if g:
                m, s = chuan[3]
                g = dict(g, xg=np.clip((g["xg"] - m) / s, -5, 5).astype(np.float32))
                if bien_the in ("no_hyp_edges", "no_edges"):
                    g.update(e=g["e"][:0], l=g["l"][:0], w=g["w"][:0])
                elif b["bo"].any() and len(g["l"]):
                    n = np.where(g["l"] == 2, g["e"][:, 1], np.where(g["l"] == 3, g["e"][:, 0], -1))
                    giu = ~((n >= 0) & b["bo"][n])
                    g.update(e=g["e"][giu], l=g["l"][giu], w=g["w"][giu])
                b["gt"] = g


def gop(ds):
    B = len(ds)
    K, S = max(1, max(len(d["ks"]) for d in ds)), max(1, max(len(d["cau"]) for d in ds))
    C, A = max(1, max(len(d["kn"]) for d in ds)), len(ds[0]["gan"])
    z = {"tok_t": torch.zeros(B, K, LEN_CUM, dtype=torch.long), "vt": torch.full((B, K, LAN, 2), -1), "xt": torch.zeros(B, K, ds[0]["xt"].shape[1]), "ct": torch.ones(B, K, dtype=torch.bool),
         "xs": torch.zeros(B, S, ds[0]["xs"].shape[1]), "cs": torch.ones(B, S, dtype=torch.bool), "ys": torch.zeros(B, S),
         "tok_k": torch.zeros(B, C, LEN_CUM, dtype=torch.long), "xk": torch.zeros(B, C, 6), "ck": torch.ones(B, C, dtype=torch.bool), "gan": torch.zeros(B, A, 2)}
    canh, loai, tr = [], [], []
    U = max(len(d["gt"]["ids"]) if d.get("gt") else 0 for d in ds)
    N = K + S + C + A + U
    if U:
        z.update(tok_g=torch.zeros(B, U, LEN_GT, dtype=torch.long), xg=torch.zeros(B, U, len(COT_GT)), cg=torch.ones(B, U, dtype=torch.bool), yg=torch.zeros(B, U))
    for b, d in enumerate(ds):
        k, s, c = len(d["ks"]), len(d["cau"]), len(d["kn"])
        z["tok_t"][b, :k] = torch.from_numpy(d["tok_t"]); z["xt"][b, :k] = torch.from_numpy(d["xt"]); z["ct"][b, :k] = torch.from_numpy(d["bo"]); z["vt"][b, :k] = torch.from_numpy(d["vt"].astype(np.int64))
        if s:
            z["xs"][b, :s] = torch.from_numpy(d["xs"]); z["cs"][b, :s] = False
            if d["ys"] is not None:
                z["ys"][b, :s] = torch.from_numpy(np.asarray(d["ys"], np.float32))
        if c:
            z["tok_k"][b, :c] = torch.from_numpy(d["tok_k"]); z["xk"][b, :c] = torch.from_numpy(d["xk"]); z["ck"][b, :c] = False
        z["gan"][b] = torch.from_numpy(d["gan"])
        if len(d["canh"]):
            e = torch.from_numpy(d["canh"]).long()
            e = e + (e >= k) * (K - k) + (e >= k + s) * (S - s) + (e >= k + s + c) * (C - c)
            canh.append(e + b * N); loai.append(torch.from_numpy(d["loai"]).long()); tr.append(torch.from_numpy(d["tr"]))
        g = d.get("gt")
        if U and g:
            u = len(g["ids"])
            for q, t in enumerate(g["ids"]):
                z["tok_g"][b, q, :len(t)] = torch.tensor(t)
            z["xg"][b, :u] = torch.from_numpy(g["xg"]); z["cg"][b, :u] = False
            if g["yg"] is not None:
                z["yg"][b, :u] = torch.from_numpy(g["yg"])
            if len(g["l"]):
                e, l, n0 = torch.from_numpy(g["e"]).long(), torch.from_numpy(g["l"]).long(), K + S + C + A
                goc = torch.stack([torch.where((l == 1), K, torch.where(l == 3, 0, n0)), torch.where((l == 0), K, torch.where(l == 2, 0, n0))], 1)
                canh.append(e + goc + b * N); loai.append(l + len(CANH)); tr.append(torch.from_numpy(g["w"]))
    z["canh"] = torch.cat(canh).t() if canh else torch.zeros(2, 0, dtype=torch.long)
    z["loai"] = torch.cat(loai) if loai else torch.zeros(0, dtype=torch.long)
    z["tr"] = torch.cat(tr) if tr else torch.zeros(0)
    return z


def mlp(a, h):
    return nn.Sequential(nn.Linear(a, h), nn.GELU(), nn.Linear(h, h))


class BoChamHaiTacVu(nn.Module):
    def __init__(self, d_model, nt, ns, h=256, lop=3, dropout=0.2, nhip=True, gt=False):
        super().__init__()
        self.nhip = nn.Linear(3 * d_model, h) if nhip else None
        self.cum, self.bai = nn.Linear(d_model, h), nn.Linear(d_model, h)
        self.cau, self.kn = nn.Linear(d_model, h), nn.Linear(d_model, h)
        self.xt, self.xs, self.xk, self.gan = mlp(nt, h), mlp(ns, h), mlp(6, h), mlp(2, h)
        self.nut = nn.Embedding(4, h)
        self.chu_y = nn.MultiheadAttention(h, 4, dropout=0.1, batch_first=True)
        self.loai = nn.Embedding(len(CANH) + (len(CANH_GT) if gt else 0), 32)
        self.gnn = nn.ModuleList(GATv2Conv(h, h // 4, heads=4, edge_dim=33, add_self_loops=False, dropout=0.1) for _ in range(lop))
        self.ff = nn.ModuleList(nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h)) for _ in range(lop))
        self.c1, self.c2 = nn.ModuleList(nn.LayerNorm(h) for _ in range(lop)), nn.ModuleList(nn.LayerNorm(h) for _ in range(lop))
        self.c0 = nn.LayerNorm(h)
        self.ra_t = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))
        self.ra_s = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))
        self.dropout = nn.Dropout(dropout)
        nn.init.constant_(self.ra_s[-1].bias, -1.8)
        if gt:
            self.xg, self.tu_g, self.nut_g = mlp(len(COT_GT), h), nn.Linear(d_model, h), nn.Parameter(torch.randn(h) * 0.02)
            self.chu_y_g, self.c3, self.c4 = nn.MultiheadAttention(h, 4, dropout=0.1, batch_first=True), nn.LayerNorm(h), nn.LayerNorm(h)
            self.ff_g = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h))
            self.ra_g = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))
            nn.init.constant_(self.ra_g[-1].bias, -1.0)

    def ngu_canh(self, enc, vt):
        """Mean state of each phrase occurrence with the states left and right of it, averaged over occurrences."""
        B, L, d = enc.shape
        co = (vt[..., 0] >= 0) & (vt[..., 1] <= L)
        a, b = vt[..., 0].clamp(0, L), vt[..., 1].clamp(0, L)
        C = F.pad(enc.float().cumsum(1), (0, 0, 1, 0))
        D = F.pad(enc.float(), (0, 0, 1, 1))
        lay = lambda T, i: T.gather(1, i.flatten(1).unsqueeze(-1).expand(-1, -1, d)).view(*i.shape, d)
        x = torch.cat([(lay(C, b) - lay(C, a)) / (b - a).clamp(min=1).unsqueeze(-1), lay(D, a), lay(D, b + 1)], -1)
        m = co.unsqueeze(-1).float()
        return (x * m).sum(2) / m.sum(2).clamp(min=1)

    def gia_thuyet(self, hg, b, che_enc, z):
        """Hypothesis tokens read the article, then are averaged into one node."""
        B, U, L = z["tok_g"].shape
        m = (z["tok_g"] != 0).unsqueeze(-1).float()
        q = self.tu_g(hg).view(B, U * L, -1)
        y, _ = self.chu_y_g(self.dropout(q), b, b, key_padding_mask=che_enc, need_weights=False)
        q = self.c3(self.dropout(q) + y)
        q = self.c4(q + self.dropout(self.ff_g(q))).view(B, U, L, -1)
        return (q * m).sum(2) / m.sum(2).clamp(min=1)

    def forward(self, nhung, enc, che_enc, vec, z, hg=None):
        def tb(t):
            m = (t != 0).unsqueeze(-1)
            return (nhung(t) * m).sum(2) / m.sum(2).clamp(min=1)
        K, S = z["xt"].size(1), z["xs"].size(1)
        ft, fs = self.xt(z["xt"]), self.xs(z["xs"])
        h = torch.cat([self.cum(tb(z["tok_t"])) + ft + self.nut.weight[0], self.cau(vec) + fs + self.nut.weight[1]], 1)
        if self.nhip is not None:
            h = torch.cat([h[:, :K] + self.nhip(self.ngu_canh(enc, z["vt"])), h[:, K:]], 1)
        b = self.bai(enc)
        a, _ = self.chu_y(self.dropout(h), b, b, key_padding_mask=che_enc, need_weights=False)
        h = self.c0(self.dropout(h) + a)
        x = torch.cat([h, self.kn(tb(z["tok_k"])) + self.xk(z["xk"]) + self.nut.weight[2], self.gan(z["gan"]) + self.nut.weight[3]], 1)
        if hg is not None:
            ag, fg = self.gia_thuyet(hg, b, che_enc, z), self.xg(z["xg"])
            x = torch.cat([x, ag + fg + self.nut_g], 1)
        elif "tok_g" in z:
            co = z["loai"] < len(CANH)
            x, z = F.pad(x, (0, 0, 0, z["tok_g"].size(1))), dict(z, canh=z["canh"][:, co], loai=z["loai"][co], tr=z["tr"][co])
        B, N, H = x.shape
        ea = torch.cat([self.loai(z["loai"]), z["tr"].unsqueeze(1)], 1)
        with torch.autocast(x.device.type, enabled=False):
            x, ea = x.float().flatten(0, 1), ea.float()
            for g, f, c1, c2 in zip(self.gnn, self.ff, self.c1, self.c2):
                if z["canh"].size(1):
                    x = c1(x + self.dropout(F.elu(g(x, z["canh"], ea))))
                x = c2(x + self.dropout(f(x)))
        x = x.view(B, N, H); self.nut_cuoi = x[:, :K + S].detach()
        t = self.ra_t(torch.cat([x[:, :K], ft, a[:, :K]], -1)).squeeze(-1).masked_fill(z["ct"], -20.0)
        s = self.ra_s(torch.cat([x[:, K:K + S], fs, a[:, K:]], -1)).squeeze(-1).masked_fill(z["cs"], -20.0)
        g = None if hg is None else self.ra_g(torch.cat([x[:, N - hg.size(1):], fg, ag], -1)).squeeze(-1).masked_fill(z["cg"], -20.0)
        return t, s, g


class MaHoa:
    """Frozen text encoder. base: the multi-task model's encoder with its self-supervised weights; vit5: the published ViT5 encoder."""

    def __init__(self, ma, name, luu="cuda", plm=""):
        self.ma, self.luu = ma, luu
        if ma == "base":
            seed = int(name.rsplit("seed", 1)[1])
            m = scoring.nap(f"{paths.RUNS_DIR}/{name}.pt", CHUNG, paths.SPLIT_DIR, 64, True, 32)
            st = {k: v for k, v in load_checkpoint_state(f"{paths.RUNS_DIR}/pretrain_seed{seed}.pt", "cuda").items() if k != "weight_logits"}
            self.model, self.pad, self.L, self.d = m[0], m[2], cfg.LEN_IN, cfg.D_MODEL
            self.model.load_state_dict(st, strict=False); self.model.eval()
            self.embedding = self.model.embedding
        else:
            from transformers import T5EncoderModel
            from . import fast_t5
            fast_t5.bat()
            self.model, self.pad, self.L, self.d, self.chieu = T5EncoderModel.from_pretrained(plm).to("cuda", dtype=torch.bfloat16).eval(), 0, MAX_LEN, 256, None
        for p in self.model.parameters():
            p.requires_grad = False

    def _nen(self, X):
        """Principal axes of a sample of rows, scaled to unit variance on average."""
        X = X.float(); tb = X.mean(0); w, U = torch.linalg.eigh(torch.cov((X - tb).T))
        U = U.flip(1)[:, :self.d]
        return tb, U / ((X - tb) @ U).std()

    def khop(self, bai, tep):
        """Projection of the ViT5 states and token embeddings, fitted once on training articles."""
        if self.ma == "base":
            return
        if not os.path.exists(tep):
            ix = np.random.RandomState(0).permutation(len(bai))[:2000]
            X = torch.cat([x[::7].float() for _, x, _ in self._chay([bai[i] for i in ix], tho=True)])
            dung = torch.unique(torch.cat([torch.from_numpy(t) for i in ix for t in bai[i]["ids"]]))
            E = self.model.shared.weight
            torch.save({"H": self._nen(X), "E": self._nen(E[dung.cuda()])}, tep)
        c = torch.load(tep, map_location="cuda")
        self.chieu = c["H"]
        self.embedding = nn.Embedding.from_pretrained((self.model.shared.weight.float() - c["E"][0]) @ c["E"][1], freeze=True)

    @torch.no_grad()
    def _chay(self, bai, tho=False):
        """Yields (article, states of its first L tokens or None, [(sentence, vector)])."""
        cs, L = [], self.L
        for i, b in enumerate(bai):
            lo, cur, vt = [], [], []
            for j, t in enumerate(b["ids"]):
                t = t[:L - 1].tolist()
                if cur and len(cur) + len(t) > L - 1:
                    lo.append((cur, vt)); cur, vt = [], []
                vt.append((j, len(cur), len(cur) + len(t))); cur = cur + t
            lo.append((cur or [1], vt))
            dau = [w for t in b["ids"] for w in t][:L - 1] or [1]
            cs.append((i, dau, None))
            if not tho:
                cs += [(i, c, v) for c, v in lo]
        cs.sort(key=lambda c: len(c[1]))
        z = 0
        while z < len(cs):
            bs = max(2, min(96, (40000 if self.ma == "base" else 9000) // max(len(cs[min(z + 95, len(cs) - 1)][1]), 1)))
            lo = cs[z:z + bs]; z += bs
            x = torch.nn.utils.rnn.pad_sequence([torch.tensor(np.array(c[1] + ([1] if self.ma != "base" else []), np.int64)) for c in lo], batch_first=True, padding_value=self.pad).cuda()
            if self.ma == "base":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    es, ek, _, _ = self.model._ma_hoa(x)
            else:
                ek = self.model(input_ids=x, attention_mask=(x != 0).long()).last_hidden_state.float()
                if not tho:
                    ek = (ek - self.chieu[0]) @ self.chieu[1]
                es = ek
            for r, (i, t, v) in enumerate(lo):
                if v is None:
                    yield i, ek[r, :len(t)], None
                else:
                    yield i, None, [(j, es[r, a:b].float().mean(0)) for j, a, b in v if b > a]

    @torch.no_grad()
    def gt(self, tok):
        """Token states of the hypotheses, (B, U, L, d)."""
        B, U, L = tok.shape
        ra = torch.zeros(B * U, L, self.d, device="cuda"); t = tok.view(-1, L)
        co = (t != 0).any(1); x = t[co]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ra[co] = self.model._ma_hoa(torch.where(x != 0, x, self.pad))[0].float()
        return ra.view(B, U, L, -1)

    def bai(self, bai):
        dai = np.array([min(max(sum(map(len, b["ids"])), 1), self.L - 1) for b in bai]); oh = np.cumsum([0] + dai.tolist())
        off = np.cumsum([0] + [len(b["cau"]) for b in bai])
        H = torch.zeros(int(oh[-1]), self.d, dtype=torch.half, device=self.luu); V = torch.zeros(int(off[-1]), self.d, dtype=torch.half, device="cuda")
        for i, h, v in self._chay(bai):
            if h is not None:
                H[oh[i]:oh[i] + len(h)] = h.half().to(self.luu)
            else:
                for j, x in v:
                    V[off[i] + j] = x.half()
        return H, oh, V, off


def lo_du_lieu(kho, enc, ix):
    H, oh, V, off = enc
    z = {k: v.cuda(non_blocking=True) for k, v in gop([kho.bai[i] for i in ix]).items()}
    dai = torch.tensor([int(oh[i + 1] - oh[i]) for i in ix]); L = int(dai.max())
    h = torch.zeros(len(ix), L, H.size(1), dtype=H.dtype, device=H.device)
    for r, i in enumerate(ix):
        h[r, :oh[i + 1] - oh[i]] = H[oh[i]:oh[i + 1]]
    h = h.cuda(non_blocking=True).float()
    che = torch.arange(L)[None] >= dai[:, None]
    v = torch.zeros(len(ix), z["xs"].size(1), V.size(1), device="cuda")
    for r, i in enumerate(ix):
        n = int(off[i + 1] - off[i])
        if n:
            v[r, :n] = V[off[i]:off[i + 1]].float()
    return z, h, che.cuda(), v


@torch.no_grad()
def cham(sc, nhung, kho, enc, bs=128, mh=None):
    """Node probabilities per article: phrases, sentences and, when mh is given, generated hypotheses."""
    sc.eval(); pt, ps, pg = [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for a in range(0, len(kho.bai), bs):
            ix = list(range(a, min(a + bs, len(kho.bai))))
            z, h, che, v = lo_du_lieu(kho, enc, ix)
            t, s, g = sc(nhung, h, che, v, z, mh.gt(z["tok_g"]) if mh is not None and "tok_g" in z else None)
            g = None if g is None else g.float().cpu().numpy()
            t, s = torch.sigmoid(t.float()).cpu().numpy(), torch.sigmoid(s.float()).cpu().numpy()
            for r, i in enumerate(ix):
                b = kho.bai[i]
                pt.append({k: float(q) for k, q, o in zip(b["ks"], t[r], b["bo"]) if not o}); ps.append(s[r, :len(b["cau"])].copy())
                pg.append(g[r, :len(b["gt"]["ids"])].copy() if g is not None and b.get("gt") else np.zeros(0, np.float32))
    return pt, ps, pg


def chay(a, mh, enc, phb, vang, seed, sinh):
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    tr = Kho(f"data/graph/{a.pack}_train", a.variant, ma=a.encoder, gt=a.hyps and f"data/graph/{a.pack}_train.{a.hyps}.gt.pkl")
    va = Kho(f"data/graph/{a.pack}_val_{a.tag}", a.variant, tr.chuan, a.encoder, gt=a.hyps and f"data/graph/{a.pack}_val_{a.tag}.{a.hyps}.gt.pkl", sinh=sinh)
    if not enc:
        mh.khop(tr.bai, f"{paths.RUNS_DIR}/vit5_projection.pt")
        enc.update({"train": mh.bai(tr.bai), "val": mh.bai(va.bai)})
        torch.cuda.empty_cache()
    print(f"[data] {time.time() - t0:.0f} s", flush=True)
    ten = f"{a.name}_two_{a.variant}{a.suffix}"
    sc = BoChamHaiTacVu(mh.d, len(tr.xt), len(tr.xs), h=a.hidden, lop=a.layers, dropout=a.dropout, nhip=not a.no_spans, gt=bool(a.hyps)).cuda()
    opt = torch.optim.AdamW(sc.parameters(), lr=a.lr, weight_decay=0.01, fused=True)
    N = len(tr.bai)
    lich = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (N // a.batch), pct_start=0.1)
    yk = [np.array([k in g for k in b["ks"]], np.float32) for b, g in zip(tr.bai, vang["train"])]
    tot, dong = -1.0, ""
    for ep in range(1, a.epochs + 1):
        sc.train(); pv = np.random.permutation(N); tb = []
        lo = [pv[x:x + a.batch].tolist() for x in range(0, N - a.batch + 1, a.batch)]
        with ThreadPoolExecutor(4) as ex:
            nap = iter(lo)
            hang = [(ix, ex.submit(lo_du_lieu, tr, enc["train"], ix)) for ix in itertools.islice(nap, 6)]
            while hang:
                ix, f = hang.pop(0)
                z, h, che, v = f.result()
                j = next(nap, None)
                if j is not None:
                    hang.append((j, ex.submit(lo_du_lieu, tr, enc["train"], j)))
                y = torch.zeros(z["ct"].shape)
                for r, i in enumerate(ix):
                    y[r, :len(yk[i])] = torch.from_numpy(yk[i])
                y = y.cuda(non_blocking=True)
                hg = mh.gt(z["tok_g"]) if "tok_g" in z else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    t, s, g = sc(mh.embedding, h, che, v, z, hg)
                t, s = t.float(), s.float()
                mt, ms = ~z["ct"], ~z["cs"]
                lt = F.binary_cross_entropy_with_logits(t[mt], y[mt])
                ls = F.binary_cross_entropy_with_logits(s[ms], z["ys"][ms])
                co = ms.any(1)
                q = torch.softmax((z["ys"] / a.temp).masked_fill(~ms, -1e4)[co], 1)
                ll = -(q * torch.log_softmax(s.masked_fill(~ms, -1e4)[co], 1)).sum(1).mean()
                loss = (0.0 if a.variant == "sum_only" else 1.0) * lt + (0.0 if a.variant == "kp_only" else a.sum_weight) * (ls + a.list_weight * ll)
                if g is not None:
                    g, mg = g.float(), ~z["cg"]; cg = mg.any(1)
                    qg = torch.softmax((z["yg"] / a.temp).masked_fill(~mg, -1e4)[cg], 1)
                    loss = loss + a.hyp_weight * (F.binary_cross_entropy_with_logits(g[mg], z["yg"][mg]) - (qg * torch.log_softmax(g.masked_fill(~mg, -1e4)[cg], 1)).sum(1).mean())
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(sc.parameters(), 1.0); opt.step(); lich.step()
                tb.append(torch.stack([lt.detach(), ls.detach(), ll.detach()]))
        pt, ps, pg = cham(sc, mh.embedding, va, enc["val"], mh=mh if a.hyps else None)
        r = ghep_tot(phb, pt, vang["val"])
        rl = float(np.mean([b["ys"][int(np.argmax(p))] if len(p) else 0.0 for b, p in zip(va.bai, ps)]))
        c = r[0] if a.variant == "kp_only" else rl if a.variant == "sum_only" else (r[0] + rl) / 2
        rg = float(np.mean([b["gt"]["yg"][int(np.argmax(p))] for b, p in zip(va.bai, pg)])) if a.hyps else 0.0
        if a.hyps:
            c = (r[0] + rl + rg) / 3
        m = torch.stack(tb).mean(0).tolist()
        print(f"epoch {ep} | loss {m[0]:.4f} {m[1]:.4f} {m[2]:.3f} | val F1 {r[0]:.4f} (T {r[1]} w {r[2]} tau {r[3]}) | val R-L best sentence {rl:.4f}" + (f" hypothesis {rg:.4f}" if a.hyps else "") + f" | {time.time() - t0:.0f} s", flush=True)
        if c > tot:
            tot, dong = c, f"F1 {r[0]:.4f} R-L {rl:.4f} epoch {ep}"
            torch.save({"st": sc.state_dict(), "args": vars(a), "chuan": tr.chuan, "chon": (*r, ep), "R-L": rl}, f"{paths.RUNS_DIR}/{ten}.pt")
            pickle.dump({"article_id": va.id, "diem_nut": pt, "diem_cau": ps, "diem_gt": pg if a.hyps else None, "chon": (*r, ep)}, open(f"{paths.RUNS_DIR}/du_doan/{a.tag}_two_{a.variant}{a.suffix}_val.pkl", "wb"))
    print("BEST", ten, f"{tot:.4f} {dong}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="multi-task checkpoint whose encoder reads the text")
    ap.add_argument("--tag", default="", help="base model whose validation hypotheses are used; default: the same checkpoint")
    ap.add_argument("--runs", nargs="+", default=["full"], help="variant[,option=value...]")
    ap.add_argument("--variant", default="full", choices=BIEN_THE)
    ap.add_argument("--pack", default="goi")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--sum-weight", type=float, default=1.0)
    ap.add_argument("--list-weight", type=float, default=0.1)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--cache", choices=["cuda", "cpu"], default="cuda", help="where encoded articles are kept")
    ap.add_argument("--encoder", choices=["base", "vit5"], default="base")
    ap.add_argument("--plm", default="")
    ap.add_argument("--hyps", default="", help="tag of the hypothesis nodes, data/graph/<pack>_*.<tag>.gt.pkl")
    ap.add_argument("--hyp-weight", type=float, default=0.5)
    ap.add_argument("--no-spans", action="store_true")
    goc = ap.parse_args()
    goc.tag = goc.tag or goc.name
    seed = int(goc.name.rsplit("seed", 1)[1])
    torch.backends.cuda.matmul.allow_tf32 = True
    vang = {"train": nhan("train"), "val": nhan("val")}
    hs = pickle.load(open(f"{paths.RUNS_DIR}/du_doan/{goc.tag}_beamtk_K8_val.pkl", "rb"))["hs"]; goc_sinh = cum_sinh(hs)
    phb = {T: [phieu(h, T) for h in hs] for T in (1.0, 2.0)}
    mh, enc = MaHoa(goc.encoder, goc.name, goc.cache, goc.plm), {}
    for r in goc.runs:
        bt, *tc = r.split(",")
        a = copy.copy(goc); a.variant = bt
        for x in tc:
            k, v = x.split("="); setattr(a, k, type(getattr(goc, k))(v))
        a.suffix = goc.suffix + "".join("_" + x.replace("=", "") for x in tc if not x.startswith("epochs"))
        print("RUN", r, flush=True)
        chay(a, mh, enc, phb, vang, seed, goc_sinh)


if __name__ == "__main__":
    main()
