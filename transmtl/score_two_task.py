"""Apply trained two-task scorers to the hypotheses of any base model.

    python -m transmtl.score_two_task --name Baseline_seed42 --tag Baseline_seed42 --split test --runs full_n3
    python -m transmtl.score_two_task --name Baseline_seed42 --tag ViT5_seed42 --split val --runs full_n3

The scorer is not retrained for a new base model. T, w and tau are chosen on validation and read back for test.
"""
import argparse
import os
import pickle

import numpy as np
import torch

from . import paths
from .score_graph import chon
from .train_scorer import ghep_tot
from .two_task_scorer import BoChamHaiTacVu, Kho, MaHoa, cham, cum_sinh
from OntoKG.light_selector import khoa, nhan, phieu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="checkpoint whose scorers are applied")
    ap.add_argument("--tag", required=True, help="base model that produced the hypotheses")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cache", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--encoder", choices=["base", "vit5"], default="base")
    ap.add_argument("--plm", default="")
    ap.add_argument("--hyps", default="", help="tag of the hypothesis nodes of this base model")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dd = f"{paths.RUNS_DIR}/du_doan"
    hs = pickle.load(open(f"{dd}/{a.tag}_beamtk_K8_{a.split}.pkl", "rb"))["hs"]
    phb = {T: [phieu(h, T) for h in hs] for T in (1.0, 2.0)}
    mat = [{khoa(c): c for h in reversed(x) for c in h[2]} for x in hs]
    mh, enc = MaHoa(a.encoder, a.name, a.cache, a.plm), {}
    for r in a.runs:
        ck = torch.load(f"{paths.RUNS_DIR}/{a.name}_two_{r}.pt", map_location="cuda", weights_only=False)
        g = ck["args"]
        kho = Kho(f"data/graph/{g['pack']}_{a.split}_{a.tag}", g["variant"], ck["chuan"], a.encoder, gt=a.hyps and f"data/graph/{g['pack']}_{a.split}_{a.tag}.{a.hyps}.gt.pkl", sinh=cum_sinh(hs))
        assert g["encoder"] == a.encoder
        if "e" not in enc:
            mh.khop(None, f"{paths.RUNS_DIR}/vit5_projection.pt")
            enc["e"] = mh.bai(kho.bai); torch.cuda.empty_cache()
        sc = BoChamHaiTacVu(mh.d, len(kho.xt), len(kho.xs), h=g["hidden"], lop=g["layers"], dropout=g["dropout"], nhip=not g["no_spans"], gt=bool(g.get("hyps"))).cuda()
        sc.load_state_dict(ck["st"])
        pt, ps, pg = cham(sc, mh.embedding, kho, enc["e"], mh=mh if a.hyps and g.get("hyps") else None)
        ten = f"{dd}/{a.tag}_two_{r}" + ("" if a.tag.rsplit("seed", 1)[1] == a.name.rsplit("seed", 1)[1] else "_bc" + a.name.rsplit("seed", 1)[1])
        c = ghep_tot(phb, pt, nhan("val")) if a.split == "val" else pickle.load(open(f"{ten}_val.pkl", "rb"))["chon"]
        _, T, w, tau = c[:4]
        kws = [[m.get(k, k) for k in chon(b, p, w, tau)] for b, p, m in zip(phb[T], pt, mat)]
        pickle.dump({"article_id": kho.id, "diem_nut": pt, "diem_cau": ps, "diem_gt": pg if a.hyps and g.get("hyps") else None, "pred_kws": kws, "chon": c}, open(f"{ten}_{a.split}.pkl", "wb"))
        print(f"{os.path.basename(ten)}_{a.split} | val F1 {c[0]:.4f} (T {T} w {w} tau {tau}) | {np.mean([len(k) for k in kws]):.2f} phrases/article", flush=True)


if __name__ == "__main__":
    main()
