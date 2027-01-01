"""Train the candidate scorer on the frozen encoder of a multi-task checkpoint; epochs are chosen on validation."""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as cfg
from . import paths, scoring
from .node_scorer import BoChamNut, KhoNut, gop_nut
from OntoKG.light_selector import f1_nguong, nhan, phieu

LUOI = np.arange(0.05, 0.9, 0.01)


def ghep_tot(b, p, vang):
    """b: per article {phrase: vote}; p: {phrase: probability}. Returns the best (F1, T, w, tau)."""
    tong, tot = sum(map(len, vang)), (0.0,)
    for T, bt in b.items():
        hop = np.array([(s.get(k, 0.0), x[k], k in g) for s, x, g in zip(bt, p, vang) for k in x], float)
        for w in np.arange(0.2, 1.01, 0.1):
            f, t = f1_nguong((1 - w) * hop[:, 0] + w * hop[:, 1], hop[:, 2], None, tong, LUOI)
            tot = max(tot, (float(f), T, float(round(w, 1)), float(round(t, 2))))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", default="M3")
    ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--no-edges", action="store_true")
    ap.add_argument("--no-article", action="store_true")
    ap.add_argument("--encoder", choices=["multitask", "pretrain"], default="pretrain")
    ap.add_argument("--finetune-lr", type=float, default=0.0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    seed = int(a.name.rsplit("seed", 1)[1])
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    chung = dict(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF, len_in=cfg.LEN_IN,
                 len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS, mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
                 mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
                 mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE, num_workers=0,
                 use_mmoe=True, device=dev, size_vocab=cfg.SIZE_VOCAB)
    t0 = time.time()
    model, tok, pad, _, _, _, ds_va, ds_te = scoring.nap(os.path.join(paths.RUNS_DIR, f"{a.name}.pt"), chung, paths.SPLIT_DIR, 64, True, 32)
    if a.encoder == "pretrain":
        from .utils import load_checkpoint_state
        st = {k: v for k, v in load_checkpoint_state(os.path.join(paths.RUNS_DIR, f"pretrain_seed{seed}.pt"), dev).items() if k != "weight_logits"}
        t = model.load_state_dict(st, strict=False)
        assert not [k for k in t.missing_keys if k.startswith(("encoder.", "embedding.", "mmoe."))], t.missing_keys[:5]
    for p in model.parameters():
        p.requires_grad = False
    kho = KhoNut(a.graph, tok, a.version, pad, a.no_edges)
    from .preprocessing import normalize_text
    vang = {"train": nhan("train"), "val": nhan("val")}
    hs = pickle.load(open(f"{paths.RUNS_DIR}/du_doan/{a.name}_beamtk_K8_val.pkl", "rb"))["hs"]
    b = {T: [phieu(h, T) for h in hs] for T in (0.5, 1.0, 2.0, 4.0)}
    assert ds_va.article_ids == kho.g.ids["val"]

    ids_bai = {"val": ds_va.inputs, "train": [(tok.encode(normalize_text(c)).ids[:cfg.LEN_IN] or [1]) for c in kho.g.noi_dung["train"]]}

    def doc(ids, hoc=False):
        x = torch.nn.utils.rnn.pad_sequence([torch.tensor(i) for i in ids], batch_first=True, padding_value=pad).to(dev)
        if not hoc:
            return x, model._ma_hoa(x)[1]
        h = model.pos_encoding(model._nhung(x, True, 0.1) * cfg.D_MODEL ** 0.5)
        h = model.encoder(h, training=True, mask=(x == pad).unsqueeze(1).unsqueeze(2))
        return x, model.mmoe(h, mask=(x != pad), return_gates=False)[1]

    def ma_hoa(tap):
        ids = ids_bai[tap]
        H = torch.zeros(len(ids), cfg.LEN_IN, cfg.D_MODEL, dtype=torch.half, device=dev)
        n = torch.tensor([len(x) for x in ids], device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for z in range(0, len(ids), 48):
                x, k = doc(ids[z:z + 48])
                H[z:z + len(x), :x.size(1)] = k.half()
        torch.cuda.empty_cache()
        return H, n

    tinh_chinh = a.finetune_lr > 0
    enc = {} if tinh_chinh else {t: ma_hoa(t) for t in ("train", "val")}
    D = {"train": [kho.bai("train", i) for i in range(len(vang["train"]))],
         "val": [kho.bai("val", i, sorted(b[1.0][i])) for i in range(len(vang["val"]))]}
    print(f"[data] {time.time() - t0:.0f} s", flush=True)
    sc = BoChamNut(cfg.D_MODEL, kho.so_dac_trung).to(dev)
    nhom = [{"params": list(sc.parameters())}]
    lr = [a.lr]
    if tinh_chinh:
        ts = list(model.encoder.parameters()) + list(model.mmoe.parameters())
        for p in ts:
            p.requires_grad = True
        nhom.append({"params": ts}); lr.append(a.finetune_lr)
    opt = torch.optim.AdamW(nhom, lr=a.lr, weight_decay=0.01)
    N = len(D["train"]); buoc = a.epochs * (N // a.batch)
    lich = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=buoc, pct_start=0.1)

    def lo(tap, ix):
        ds = [D[tap][i] for i in ix]
        nut = tuple(t.to(dev, non_blocking=True) for t in gop_nut(ds))
        if tinh_chinh:
            x, k = doc([ids_bai[tap][i] for i in ix], sc.training)
            return ds, nut, k.float(), x == pad
        H, n = enc[tap]
        it = torch.as_tensor(ix, device=dev)
        L = int(n[it].max())
        return ds, nut, H[it, :L].float() * (0.0 if a.no_article else 1.0), torch.arange(L, device=dev)[None] >= n[it][:, None]

    def cham(tap):
        sc.eval(); model.eval(); ra = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for z in range(0, len(D[tap]), 128):
                ds, nut, h, che = lo(tap, list(range(z, min(z + 128, len(D[tap])))))
                q = torch.sigmoid(sc(model.embedding, h, che, nut).float()).cpu().numpy()
                ra += [dict(zip(d[0], q[j].tolist())) for j, d in enumerate(ds)]
        return ra

    tot = (0.0,)
    for ep in range(1, a.epochs + 1):
        sc.train(); tb = []
        if tinh_chinh:
            model.train()
        pv = np.random.permutation(N)
        for z in range(0, N - a.batch + 1, a.batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ds, nut, h, che = lo("train", pv[z:z + a.batch].tolist())
            y = torch.zeros(nut[2].shape, device=dev)
            for j, d in enumerate(ds):
                g = vang["train"][pv[z + j]]
                y[j, :len(d[0])] = torch.tensor([k in g for k in d[0]], dtype=torch.float)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = sc(model.embedding, h, che, nut)
            m = ~nut[2]
            loss = F.binary_cross_entropy_with_logits(o.float()[m], y[m])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in nhom for p in g["params"]], 1.0); opt.step(); lich.step()
            tb.append(loss.detach())
        p = cham("val")
        r = ghep_tot({T: b[T] for T in (1.0, 2.0)}, p, vang["val"])
        rieng = ghep_tot({1.0: [{} for _ in p]}, p, vang["val"])
        print(f"epoch {ep} | train BCE {torch.stack(tb).mean():.4f} | val F1 combined {r[0]:.4f} (T {r[1]} w {r[2]} tau {r[3]}) | "
              f"scorer alone {rieng[0]:.4f} | {time.time() - t0:.0f} s", flush=True)
        if r[0] > tot[0]:
            tot = (*r, ep)
            torch.save({"st": sc.state_dict(), "ma_hoa": {k: v for k, v in model.state_dict().items() if k.startswith(("encoder.", "mmoe."))} if tinh_chinh else None, "args": vars(a), "chon": tot}, f"{paths.RUNS_DIR}/{a.name}_{a.version}{a.suffix}_scorer.pt")
    print("BEST", a.name, a.version + a.suffix, tot, flush=True)


if __name__ == "__main__":
    main()
