"""Rebuild the candidates with every label, title, summary and topic of val/test destroyed; the output must not change."""
import argparse
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--graph", default="data/graph/keyphrase_graph.pkl")
ap.add_argument("--wikidata", default=None)
ap.add_argument("--rebuild", action="store_true", help="rebuild the reference too; use with PYTHONHASHSEED=0 when ties make two builds differ")
a = ap.parse_args()
with tempfile.TemporaryDirectory() as t:
    for tap in ("train", "val", "test"):
        d = pd.read_csv(f"data/split/{tap}.csv")
        if tap != "train":
            for c in d.columns.difference(["article_id", "content"]):
                d[c] = "XOA"
        d.to_csv(os.path.join(t, f"{tap}.csv"), index=False)
    out = os.path.join(t, "g.pkl")
    wd = ["--wikidata", a.wikidata] if a.wikidata else []
    subprocess.run([sys.executable, "-m", "OntoKG.build_candidates", "--split-dir", t, "--out", out, *wd], check=True)
    if a.rebuild:
        a.graph = os.path.join(t, "goc.pkl")
        subprocess.run([sys.executable, "-m", "OntoKG.build_candidates", "--out", a.graph, *wd], check=True)
    A, B = pickle.load(open(a.graph, "rb")), pickle.load(open(out, "rb"))
for tap in ("train", "val", "test"):
    x, y = A["ung_vien"][tap], B["ung_vien"][tap]
    assert len(x) == len(y) and all(p[0] == q[0] and np.array_equal(p[1], q[1]) and np.array_equal(p[2], q[2]) for p, q in zip(x, y)), tap
    print(tap, len(x), "identical")
G = A["graph"]
assert not any((G.fold[ix[s > 0]] == G.fold[i]).any() for i, (ix, s) in enumerate(G.gan["train"]))
assert all(max(ix) < len(G.vang) for t in ("val", "test") for ix, _ in G.gan[t])
print("PASS")
