"""Keyphrases of a multi-task checkpoint combined with a trained candidate scorer.

T, w and tau were chosen on validation by train_scorer. Writes Results_Score/du_doan/<name>_<version>_<split>_dothi.pkl.
"""
import argparse
import os
import pickle

import numpy as np
import torch

from . import config as cfg
from . import paths, scoring
from .node_scorer import BoChamNut, KhoNut, gop_nut
from .utils import load_checkpoint_state
from OntoKG.light_selector import khoa, phieu

CHUNG = dict(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF, len_in=cfg.LEN_IN,
             len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS, mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
             mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
             mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE, num_workers=0,
             use_mmoe=True, device="cuda", size_vocab=cfg.SIZE_VOCAB)


def chon(s, p, w, tau):
    return [k for k in p if (1 - w) * s.get(k, 0.0) + w * p[k] >= tau - 1e-12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--versions", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--control", choices=["shuffle"], default=None)
    a = ap.parse_args()
    seed = a.name.rsplit("seed", 1)[1]
    model, tok, pad, _, _, _, ds_va, ds_te = scoring.nap(os.path.join(paths.RUNS_DIR, f"{a.name}.pt"), CHUNG, paths.SPLIT_DIR, 64, True, 32)
    st = {k: v for k, v in load_checkpoint_state(os.path.join(paths.RUNS_DIR, f"pretrain_seed{seed}.pt"), "cuda").items() if k != "weight_logits"}
    model.load_state_dict(st, strict=False); model.eval()
    ds = ds_va if a.split == "val" else ds_te
    hs = pickle.load(open(f"{paths.RUNS_DIR}/du_doan/{a.name}_beamtk_K8_{a.split}.pkl", "rb"))["hs"]
    mat = [{khoa(c): c for h in reversed(x) for c in h[2]} for x in hs]
    for v in a.versions.split(","):
        ck = torch.load(f"{paths.RUNS_DIR}/{a.name}_{v}_scorer.pt", map_location="cuda", weights_only=False)
        _, T, w, tau, ep = ck["chon"]
        kho = KhoNut(a.graph, tok, ck["args"]["version"], pad, ck["args"]["no_edges"])
        assert ds.article_ids == kho.g.ids[a.split]
        sc = BoChamNut(cfg.D_MODEL, kho.so_dac_trung).to("cuda"); sc.load_state_dict(ck["st"]); sc.eval()
        b = [phieu(h, T) for h in hs]
        n = len(b)
        if a.control == "shuffle":
            g = kho.g.gan[a.split]; kho.g.gan[a.split] = [g[(i + 1) % n] for i in range(n)]
            u = kho.uv[a.split]
            doi = []
            for i in range(n):
                x = kho.g.bai(a.split, i); uv = x.ung_vien(); ks = sorted(uv)
                doi.append((ks, np.array([uv[k] for k in ks], np.int8), np.array([x.dac_trung(k) for k in ks], np.float32).reshape(-1, len(kho.cot))))
            kho.uv[a.split] = doi
        ra, xs = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for z in range(0, n, 64):
                ix = range(z, min(z + 64, n))
                D = [kho.bai(a.split, i, sorted(b[i])) for i in ix]
                x = torch.nn.utils.rnn.pad_sequence([torch.tensor(ds.inputs[i]) for i in ix], batch_first=True, padding_value=pad).to("cuda")
                nut = tuple(t.to("cuda") for t in gop_nut(D))
                q = torch.sigmoid(sc(model.embedding, model._ma_hoa(x)[1].float(), x == pad, nut).float()).cpu().numpy()
                for j, i in enumerate(ix):
                    p = dict(zip(D[j][0], q[j].tolist()))
                    xs.append(p)
                    ra.append([mat[i].get(k) or kho.g.mat.get(k, k) for k in chon(b[i], p, w, tau)])
        out = f"{paths.RUNS_DIR}/du_doan/{a.name}_{v}{'_xao' if a.control else ''}_{a.split}_dothi.pkl"
        pickle.dump({"article_id": ds.article_ids, "pred_kws": ra, "diem_nut": xs, "chon": ck["chon"]}, open(out, "wb"))
        print(f"{out} | val F1 when chosen {ck['chon'][0]:.4f} (epoch {ep}, T {T}, w {w}, tau {tau}) | {np.mean([len(r) for r in ra]):.2f} phrases/article", flush=True)


if __name__ == "__main__":
    main()
