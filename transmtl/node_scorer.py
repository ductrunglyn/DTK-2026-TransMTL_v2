"""Candidate nodes of the keyphrase graph and the network that scores them against the article."""
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from OntoKG.keyphrase_graph import DO_THI, LANG_GIENG, VAN_BAN
from OntoKG.ontology import ONTO

LOAI_CANH = 6
PHIEN_BAN = {"M1": (1, VAN_BAN, False), "M2": (3, VAN_BAN + LANG_GIENG, False), "M3": (7, VAN_BAN + LANG_GIENG + DO_THI, True),
             "M4": (15, VAN_BAN + LANG_GIENG + DO_THI + ONTO, True)}
LEN_CUM = 10
DI_CUNG_MIN = 0.05


class KhoNut:
    def __init__(self, path, tokenizer, phien_ban="M3", pad=0, che_canh=False):
        d = pickle.load(open(path, "rb"))
        self.g, self.cot, self.pb = d["graph"], d["cot"], phien_ban
        self.che, ten, self.co_canh = PHIEN_BAN[phien_ban]
        self.co_canh = self.co_canh and not che_canh
        self.c = [self.cot.index(x) for x in ten]
        self.tok, self.pad, self.uv = tokenizer, pad, d["ung_vien"]
        x = np.concatenate([u[2][(u[1] & self.che) > 0] for u in self.uv["train"]])[:, self.c]
        x = np.sign(x) * np.log1p(np.abs(x))
        self.tb, self.dl = x.mean(0), x.std(0) + 1e-6
        self.so_dac_trung = len(self.c)
        self._ma = {}
        self.vi_tri = {t: {a: i for i, a in enumerate(self.g.ids[t])} for t in self.g.ids}

    def ma(self, k):
        if k not in self._ma:
            t = self.tok.encode(" " + self.g.mat.get(k, k)).ids[:LEN_CUM]
            self._ma[k] = t + [self.pad] * (LEN_CUM - len(t))
        return self._ma[k]

    def bai(self, tap, i, them=()):
        ks, ng, x = self.uv[tap][i]
        m = (ng & self.che) > 0
        ks = [k for k, e in zip(ks, m) if e]
        x = x[m]
        them = [k for k in them if k not in set(ks)]
        if them:
            b = self.g.bai(tap, i)
            x = np.concatenate([x, np.array([b.dac_trung(k) for k in them], np.float32)])
            ks = ks + them
        if not ks:
            ks, x = ["<unk>"], np.zeros((1, len(self.cot)), np.float32)
        x = x[:, self.c]
        x = (np.sign(x) * np.log1p(np.abs(x)) - self.tb) / self.dl
        canh, loai, tr = [], [], []
        gan = np.zeros((0, 2), np.float32)
        if self.co_canh:
            vt = {k: n for n, k in enumerate(ks)}
            st = self.g.tk[self.g.fold[i] if tap == "train" else -1]
            ix, s = self.g.gan[tap][i]
            gan = np.stack([s, np.arange(len(s)) / len(s)], 1).astype(np.float32)
            for a, (j, q) in enumerate(zip(ix, s)):
                if q <= 0:
                    continue
                for k in self.g.vang[j]:
                    if k in vt:
                        canh += [(len(ks) + a, vt[k]), (vt[k], len(ks) + a)]; loai += [0, 1]; tr += [q, q]
            for k, n in vt.items():
                if st.df[k] >= 3 and k in st.co:
                    for b, v in st.co[k].items():
                        if b in vt and v / st.df[k] >= DI_CUNG_MIN:
                            canh.append((n, vt[b])); loai.append(2); tr.append(v / st.df[k])
            if self.pb == "M4":
                for x_, y_, l in self.g.bai(tap, i).onto.canh(ks):
                    canh.append((x_, y_)); loai.append(3 + l); tr.append(1.0)
        return (ks, np.array([self.ma(k) for k in ks], np.int64), np.clip(x, -5, 5).astype(np.float32), gan,
                np.array(canh, np.int64).reshape(-1, 2), np.array(loai, np.int64), np.array(tr, np.float32))


def gop_nut(ds):
    B, K, A = len(ds), max(len(d[0]) for d in ds), max(len(d[3]) for d in ds)
    tok = torch.zeros(B, K, LEN_CUM, dtype=torch.long)
    x = torch.zeros(B, K, ds[0][2].shape[1])
    che = torch.ones(B, K, dtype=torch.bool)
    gan = torch.zeros(B, A, 2)
    canh, loai, tr = [], [], []
    for b, (ks, t, f, g, e, l, w) in enumerate(ds):
        n = len(ks)
        tok[b, :n] = torch.from_numpy(t); x[b, :n] = torch.from_numpy(f); che[b, :n] = False
        if len(g):
            gan[b, :len(g)] = torch.from_numpy(g)
        if len(e):
            e = torch.from_numpy(e)
            canh.append(torch.where(e >= n, e - n + K, e) + b * (K + A)); loai.append(torch.from_numpy(l)); tr.append(torch.from_numpy(w))
    canh = torch.cat(canh).t() if canh else torch.zeros(2, 0, dtype=torch.long)
    loai = torch.cat(loai) if loai else torch.zeros(0, dtype=torch.long)
    tr = torch.cat(tr) if tr else torch.zeros(0)
    return tok, x, che, gan, canh, loai, tr


class BoChamNut(nn.Module):
    def __init__(self, d_model, so_dac_trung, h=256, dropout=0.2, lop_do_thi=2, loai_canh=LOAI_CANH):
        super().__init__()
        self.cum = nn.Linear(d_model, h)
        self.so = nn.Sequential(nn.Linear(so_dac_trung, h), nn.GELU(), nn.Linear(h, h))
        self.bai = nn.Linear(d_model, h)
        self.chu_y = nn.MultiheadAttention(h, 4, dropout=0.1, batch_first=True)
        self.gan = nn.Sequential(nn.Linear(2, h), nn.GELU(), nn.Linear(h, h))
        self.loai = nn.Embedding(loai_canh, 32)
        self.do_thi = nn.ModuleList(GATv2Conv(h, h // 4, heads=4, edge_dim=33, add_self_loops=False, dropout=0.1) for _ in range(lop_do_thi))
        self.chuan = nn.ModuleList(nn.LayerNorm(h) for _ in range(lop_do_thi + 1))
        self.ra = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, nhung, enc, che_enc, nut):
        tok, x, che, gan, canh, loai, tr = nut
        B, K, _ = tok.shape
        m = (tok != 0).unsqueeze(-1)
        e = (nhung(tok) * m).sum(2) / m.sum(2).clamp(min=1)
        so = self.so(x)
        h = self.dropout(self.cum(e) + so)
        b = self.bai(enc)
        a, _ = self.chu_y(h, b, b, key_padding_mask=che_enc, need_weights=False)
        h = self.chuan[0](h + a)
        if canh.size(1):
            z = torch.cat([h, self.gan(gan)], 1).flatten(0, 1)
            ea = torch.cat([self.loai(loai), tr.unsqueeze(1)], 1)
            with torch.autocast(z.device.type, enabled=False):
                z = z.float(); ea = ea.float()
                for g, c in zip(self.do_thi, self.chuan[1:]):
                    z = c(z + self.dropout(F.elu(g(z, canh, ea))))
            h = z.view(B, -1, z.size(-1))[:, :K]
        return self.ra(torch.cat([h, so, a], -1)).squeeze(-1).masked_fill(che, -20.0)
