"""Generated summaries read the scored OntoKG: phrase and sentence nodes send messages to the hypotheses, never the reverse.

    python -m transmtl.hypothesis_reader --name Baseline_seed42 --runs full no_onto --tags ViT5_seed42
    python -m transmtl.hypothesis_reader --name Baseline_seed42 --runs full no_onto --tags ViT5_seed42 Baseline_seed42 --apply test

The two-task scorer is frozen, so its keyphrase and sentence scores are those of the scorer itself. --no-graph keeps the
article and the hypotheses but removes every node of the graph. Writes du_doan/<tag>_<doc|van_ban>_<run>_<split>.pkl.
"""
import argparse
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from . import paths
from .two_task_scorer import BoChamHaiTacVu, Kho, MaHoa, cum_sinh, lo_du_lieu, mlp
from OntoKG.hypothesis_nodes import CANH_GT, COT_GT
from OntoKG.pack_graph import CANH

DOC = [len(CANH) + CANH_GT.index(t) for t in ("cau_gt", "tk_gt")]
NHAU = len(CANH) + CANH_GT.index("gt_gt")


class DocDoThi(nn.Module):
    def __init__(self, d_model, h=256, lop=2, dropout=0.3, do_thi=True):
        super().__init__()
        self.do_thi = do_thi
        self.tu, self.bai, self.xg = nn.Linear(d_model, h), nn.Linear(d_model, h), mlp(len(COT_GT), h)
        self.chu_y, self.c1, self.c2 = nn.MultiheadAttention(h, 4, dropout=0.1, batch_first=True), nn.LayerNorm(h), nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h))
        self.nguon, self.nut = nn.Linear(h + 1, h), nn.Embedding(2, h)
        self.loai = nn.Embedding(len(CANH_GT), 32)
        self.gnn = nn.ModuleList(GATv2Conv(h, h // 4, heads=4, edge_dim=33, add_self_loops=False, dropout=0.1) for _ in range(lop))
        self.cg = nn.ModuleList(nn.LayerNorm(h) for _ in range(lop))
        self.ra = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))
        self.dropout = nn.Dropout(dropout)
        nn.init.constant_(self.ra[-1].bias, -1.0)

    def forward(self, hg, enc, che, nut, diem, z):
        B, U, L, _ = hg.shape
        m = (z["tok_g"] != 0).unsqueeze(-1).float()
        q, b = self.tu(hg).view(B, U * L, -1), self.bai(enc)
        y, _ = self.chu_y(self.dropout(q), b, b, key_padding_mask=che, need_weights=False)
        q = self.c1(self.dropout(q) + y)
        q = self.c2(q + self.dropout(self.ff(q))).view(B, U, L, -1)
        a, f = (q * m).sum(2) / m.sum(2).clamp(min=1), self.xg(z["xg"])
        h, H = a + f, a.size(-1)
        K, S = z["xt"].size(1), z["xs"].size(1)
        N = K + S + z["xk"].size(1) + z["gan"].size(1) + U
        co = z["loai"] == NHAU
        if self.do_thi:
            co = co | (z["loai"] == DOC[0]) | (z["loai"] == DOC[1])
        e, l = z["canh"][:, co], z["loai"][co] - len(CANH)
        ea = torch.cat([self.loai(l), z["tr"][co].unsqueeze(1)], 1)
        with torch.autocast(h.device.type, enabled=False):
            h, ea = h.float(), ea.float()
            n = self.nguon(torch.cat([nut.float(), diem.float().clamp(-8, 8).unsqueeze(-1)], -1))
            n = n + torch.cat([self.nut.weight[0].expand(K, -1), self.nut.weight[1].expand(S, -1)])
            for g, c in zip(self.gnn, self.cg):
                x = torch.cat([n, h.new_zeros(B, N - K - S - U, H), h], 1).flatten(0, 1)
                h = c(h + self.dropout(F.elu(g(x, e, ea))).view(B, N, H)[:, N - U:])
        return self.ra(torch.cat([h, a, f], -1)).squeeze(-1).masked_fill(z["cg"], -20.0)


def loc(kho):
    """Keep the articles that have hypotheses; returns their positions."""
    ix = [i for i, b in enumerate(kho.bai) if b.get("gt")]
    kho.bai = [kho.bai[i] for i in ix]
    return ix


def buoc(sc, doc, mh, kho, enc, ix):
    z, h, che, v = lo_du_lieu(kho, enc, ix)
    with torch.no_grad():
        t, s, _ = sc(mh.embedding, h, che, v, z)
        hg = mh.gt(z["tok_g"])
    return doc(hg, h, che, sc.nut_cuoi, torch.cat([t, s], 1), z).float(), z


@torch.no_grad()
def cham(sc, doc, mh, kho, enc, bs=64):
    doc.eval(); ra = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for a in range(0, len(kho.bai), bs):
            ix = list(range(a, min(a + bs, len(kho.bai))))
            g = buoc(sc, doc, mh, kho, enc, ix)[0].cpu().numpy()
            ra += [g[r, :len(kho.bai[i]["gt"]["ids"])].copy() for r, i in enumerate(ix)]
    return ra


def nap(a, run, kieu):
    """Frozen scorer of a run with the normalisation of its features."""
    ck = torch.load(f"{paths.RUNS_DIR}/{a.name}_two_{run}.pt", map_location="cuda", weights_only=False)
    tep = f"{paths.RUNS_DIR}/{a.name}_{kieu}_{run}.pt"
    if a.apply:
        cd = torch.load(tep, map_location="cuda", weights_only=False)
        return ck, tep, cd, cd["chuan"]
    x = np.concatenate([q["xg"] for q in pickle.load(open(f"data/graph/{ck['args']['pack']}_train.{a.hyps}.gt.pkl", "rb")) if q])
    return ck, tep, None, list(ck["chuan"][:3]) + [(x.mean(0), x.std(0) + 1e-6)]


def kho(a, g, sp, tag, chuan):
    f = f"data/graph/{g['pack']}_{sp}" + (f"_{tag}" if tag else "")
    k = Kho(f, g["variant"], chuan, gt=f"{f}.{a.hyps}.gt.pkl", sinh=cum_sinh(pickle.load(open(f"{paths.RUNS_DIR}/du_doan/{tag}_beamtk_K8_{sp}.pkl", "rb"))["hs"]) if tag else None)
    k.n = len(k.bai); k.vt = loc(k)
    return k


def ghi(k, p, tep):
    ra = [np.zeros(0, np.float32)] * k.n
    for i, x in zip(k.vt, p):
        ra[i] = x
    pickle.dump({"article_id": k.id, "diem_gt": ra}, open(tep, "wb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="multi-task checkpoint whose two-task scorers are read")
    ap.add_argument("--runs", nargs="+", default=["full"], help="frozen scorers")
    ap.add_argument("--tags", nargs="+", required=True, help="base models whose hypotheses are scored; training uses the first one")
    ap.add_argument("--hyps", default="gt")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--apply", choices=["", "val", "test"], default="")
    a = ap.parse_args()
    seed, t0, enc = int(a.name.rsplit("seed", 1)[1]), time.time(), {}
    torch.backends.cuda.matmul.allow_tf32 = True
    kieu, mh = "van_ban" if a.no_graph else "doc", MaHoa("base", a.name, "cpu")

    def ma(sp, k):
        if sp not in enc:
            enc[sp] = k.vt, mh.bai(k.bai)
        assert enc[sp][0] == k.vt
        return enc[sp][1]

    for run in a.runs:
        torch.manual_seed(seed); np.random.seed(seed)
        ck, tep, cd, chuan = nap(a, run, kieu); g = ck["args"]
        sc = None
        for tag in a.tags if a.apply else a.tags[:1]:
            sp = a.apply or "val"
            va = kho(a, g, sp, tag, chuan); ev = ma(sp, va)
            if sc is None:
                sc = BoChamHaiTacVu(mh.d, len(va.xt), len(va.xs), h=g["hidden"], lop=g["layers"], dropout=g["dropout"], nhip=not g["no_spans"]).cuda().eval()
                sc.load_state_dict(ck["st"])
                for q in sc.parameters():
                    q.requires_grad = False
                doc = DocDoThi(mh.d, lop=a.layers, dropout=a.dropout, do_thi=not a.no_graph).cuda()
            ra = f"{paths.RUNS_DIR}/du_doan/{tag}_{kieu}_{run}_{sp}.pkl"
            if a.apply:
                doc.load_state_dict(cd["st"]); ghi(va, cham(sc, doc, mh, va, ev), ra); print(f"{tag}_{kieu}_{run}_{sp} | {time.time() - t0:.0f} s", flush=True)
        if a.apply:
            continue
        tr = kho(a, g, "train", "", chuan); et, N, tot = ma("train", tr), len(tr.bai), (-1.0, 0)
        print(f"RUN {kieu} {run} | {N} training articles | {time.time() - t0:.0f} s", flush=True)
        opt = torch.optim.AdamW(doc.parameters(), lr=a.lr, weight_decay=0.05, fused=True)
        lich = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (N // a.batch), pct_start=0.1)
        for ep in range(1, a.epochs + 1):
            doc.train(); pv, tb = np.random.permutation(N), []
            for x in range(0, N - a.batch + 1, a.batch):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p, z = buoc(sc, doc, mh, tr, et, pv[x:x + a.batch].tolist())
                m = ~z["cg"]
                q = torch.softmax((z["yg"] / a.temp).masked_fill(~m, -1e4), 1)
                l1 = F.binary_cross_entropy_with_logits(p[m], z["yg"][m]); l2 = -(q * torch.log_softmax(p.masked_fill(~m, -1e4), 1)).sum(1).mean()
                opt.zero_grad(); (l1 + l2).backward(); nn.utils.clip_grad_norm_(doc.parameters(), 1.0); opt.step(); lich.step()
                tb.append(torch.stack([l1.detach(), l2.detach()]))
            p = cham(sc, doc, mh, va, ev)
            rg = float(np.mean([b["gt"]["yg"][int(np.argmax(x))] for b, x in zip(va.bai, p)]))
            print(f"epoch {ep} | loss {' '.join(f'{v:.4f}' for v in torch.stack(tb).mean(0).tolist())} | val R-L of the top hypothesis {rg:.4f} | {time.time() - t0:.0f} s", flush=True)
            if rg > tot[0]:
                tot = (rg, ep); torch.save({"st": doc.state_dict(), "args": vars(a), "chuan": chuan}, tep); ghi(va, p, ra)
        print("BEST", f"{a.name}_{kieu}_{run}", f"R-L {tot[0]:.4f} epoch {tot[1]}", flush=True)


if __name__ == "__main__":
    main()
