"""Best K summary hypotheses of a multi-task checkpoint, or K samples. Writes Results_Score/du_doan/<name>_{beamtt,mautt}_K<K>_<split>.pkl."""
import argparse
import os
import pickle
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from . import paths, scoring
from .data_utils import CollateCPU
from .fast_sampling import lay_mau
from .score_graph import CHUNG
from .trainer import _decode_ids_to_text

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--beam", type=int, default=8)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--sample", type=int, default=0, help="draw this many samples instead of beams")
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--check", action="store_true", help="compare the cached decoder with the original one")
ap.add_argument("--limit", type=int, default=0, help="use only this many randomly drawn articles")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True
model, tok, pad, _, _, ds, va, te = scoring.nap(f"{paths.RUNS_DIR}/{a.name}.pt", CHUNG, paths.SPLIT_DIR, 64, True, 32)
d = va if a.split == "val" else te
xep = sorted(np.random.RandomState(0).permutation(len(d))[:a.limit or len(d)].tolist(), key=lambda i: len(d.inputs[i]))
ra_tep = f"{paths.RUNS_DIR}/du_doan/{a.name}_{'mau' if a.sample else 'beam'}tt_K{a.sample or a.beam}_{a.split}.pkl"
ra = pickle.load(open(ra_tep + ".phan", "rb")) if os.path.exists(ra_tep + ".phan") else {}
xep = [i for i in xep if i not in ra]
L = DataLoader(Subset(d, xep), batch_size=a.batch, shuffle=False, collate_fn=CollateCPU(pad_idx=pad, vocab_size=ds.vocab_size))
t0 = time.time()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.check):
    for n, b in enumerate(L):
        if a.sample:
            torch.manual_seed(int(xep[n * a.batch]))
            hs = lay_mau(model, b[0].cuda(), a.sample, a.temperature, a.top_p, kiem_tra=a.check)
        else:
            hs = model.sinh_beam(b[0].cuda(), "sum", beam=a.beam, lp=1.0, ngram_block=3, tat_ca=True, tra_diem=True)
        for i, h in zip(xep[n * a.batch:], hs):
            ra[i] = [(x, t, _decode_ids_to_text(y, tok, model.idx2word, pad, model.cls_idx, model.sep_idx)) for x, t, y in h]
        if n % 10 == 9:
            pickle.dump(ra, open(ra_tep + ".tam", "wb")); os.replace(ra_tep + ".tam", ra_tep + ".phan")
        if n % 10 == 0:
            print(f"{n}/{len(L)} | {time.time() - t0:.0f} s", flush=True)
co = sorted(ra)
pickle.dump({"article_id": [d.article_ids[i] for i in co], "hs": [ra[i] for i in co]}, open(ra_tep, "wb"))
if os.path.exists(ra_tep + ".phan"):
    os.remove(ra_tep + ".phan")
print("DONE", a.name, a.split, f"{time.time() - t0:.0f} s", flush=True)
