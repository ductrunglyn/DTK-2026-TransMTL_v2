"""Rebuild the two-task OntoKG with labels destroyed; what the affected articles see must not change.

    python -m OntoKG.check_two_task --destroy heldout   every column of val/test except the content
    python -m OntoKG.check_two_task --destroy fold0     title, summary and keyphrases of one training fold
"""
import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--destroy", choices=["heldout", "fold0"], required=True)
ap.add_argument("--graph", default="data/graph/keyphrase_graph_n5.pkl")
ap.add_argument("--two-task", default="data/graph/two_task_n5.pkl")
a = ap.parse_args()
G = pickle.load(open(a.graph, "rb"))["graph"]
goc = os.getcwd()
with tempfile.TemporaryDirectory() as t:
    os.makedirs(f"{t}/data/split"); os.makedirs(f"{t}/data/graph")
    os.symlink(f"{goc}/data/graph/entities.pkl", f"{t}/data/graph/entities.pkl")
    rng = np.random.RandomState(1)
    for tap in ("train", "val", "test"):
        d = pd.read_csv(f"data/split/{tap}.csv")
        cot = d.columns.difference(["article_id", "content"])
        if a.destroy == "heldout" and tap != "train":
            d[cot] = "XOA"
        if a.destroy == "fold0" and tap == "train":
            ix = np.where(G.fold == 0)[0]
            d.loc[ix, cot] = d.loc[rng.permutation(ix), cot].values
        d.to_csv(f"{t}/data/split/{tap}.csv", index=False)
    env = {**os.environ, "PYTHONPATH": goc, "PYTHONHASHSEED": "0"}
    for lenh in (["OntoKG.build_candidates"], ["OntoKG.neighbours", "--out", "data/graph/n.pkl"], ["OntoKG.build_two_task", "--graph", "data/graph/n.pkl", "--out", "data/graph/tt.pkl"]):
        subprocess.run([sys.executable, "-m", *lenh], check=True, cwd=t, env=env, stdout=subprocess.DEVNULL)
    B = pickle.load(open(f"{t}/data/graph/tt.pkl", "rb"))
A = pickle.load(open(a.two_task, "rb"))
for tap in ("train", "val", "test") if a.destroy == "heldout" else ("train",):
    ix = range(len(A["tu_khoa"][tap])) if a.destroy == "heldout" else np.where(G.fold == 0)[0]
    tk = [i for i in ix if (p := A["tu_khoa"][tap][i])[0] == (q := B["tu_khoa"][tap][i])[0] and np.array_equal(p[2], q[2])]
    ca = [i for i in ix if (p := A["cau"][tap][i])[0] == (q := B["cau"][tap][i])[0] and np.array_equal(p[2], q[2])]
    for i in sorted(set(ix) - (set(tk) & set(ca)))[:10]:
        p, q = A["tu_khoa"][tap][i], B["tu_khoa"][tap][i]; c, e = A["cau"][tap][i][2], B["cau"][tap][i][2]
        cot = sorted({A["cot_tk"][j] for j in np.where((p[2] != q[2]).any(0))[0]}) if p[0] == q[0] else [f"candidates differ: {set(p[0]) ^ set(q[0])}"]
        print("   differs", i, G.ids[tap][i], cot, [A["cot_cau"][j] for j in np.where((c != e).any(0))[0]])
    print(f"{a.destroy} | {tap}: identical keyphrase nodes {len(tk)}/{len(ix)}, identical sentence nodes {len(ca)}/{len(ix)}", flush=True)
