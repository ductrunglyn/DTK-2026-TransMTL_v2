"""Candidates and features of every article.   python -m OntoKG.build_candidates"""
import argparse
import pickle
import time
from multiprocessing import Pool

import numpy as np

from OntoKG.keyphrase_graph import COT, DoThiTuKhoa
from OntoKG.ontology import ONTO, Onto

G = None


def mot(x):
    b = G.bai(*x)
    u = b.ung_vien()
    ks = sorted(u)
    return ks, np.array([u[k] for k in ks], np.int8), np.array([b.dac_trung(k) for k in ks], np.float32).reshape(-1, len(COT) + (len(ONTO) if G.onto else 0))


def main():
    global G
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/split")
    ap.add_argument("--entities", default="data/graph/entities.pkl")
    ap.add_argument("--out", default="data/graph/keyphrase_graph.pkl")
    ap.add_argument("--wikidata", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    G = DoThiTuKhoa(a.split_dir, a.entities)
    G.lang_gieng()
    if a.wikidata:
        G.onto = Onto(a.wikidata, G)
        print(f"[ontology] {len(G.onto.q)} linked names, {len(set(G.onto.q.values()))} entities", flush=True)
    print(f"[graph] {time.time() - t0:.0f} s", flush=True)
    ra = {}
    with Pool(a.workers) as p:
        for t in ("train", "val", "test"):
            ra[t] = p.map(mot, [(t, i) for i in range(len(G.ids[t]))], chunksize=64)
            print(f"[{t}] {np.mean([len(x[0]) for x in ra[t]]):.1f} candidates per article | {time.time() - t0:.0f} s", flush=True)
    pickle.dump({"graph": G, "ung_vien": ra, "cot": COT + (ONTO if G.onto else [])}, open(a.out, "wb"), protocol=5)
    print(f"DONE -> {a.out} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
