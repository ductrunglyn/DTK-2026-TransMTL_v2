"""Subgraphs written by OntoKG.build_subgraphs, indexed by article id.

OKG_CONTROL changes the subgraphs for control experiments:
  empty    no nodes at all
  shuffle  every article receives the subgraph of another article of the same split
  noedges  entities without relations
"""
import os

import numpy as np
import torch

_RONG = (np.zeros(0, dtype=np.int64), np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.int64))


class DoThi:
    def __init__(self, path, doi_chung=None):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.x, self.num_relations, self.articles = d["x"], d["num_relations"], d["articles"]
        self.doi_chung = doi_chung
        print(f"[OntoKG] {path}: {len(self.articles)} subgraphs, {len(self.x)} nodes | control: {doi_chung}", flush=True)

    def cua(self, ids):
        ds = [self.articles[i] for i in ids]
        if self.doi_chung == "empty":
            return [_RONG] * len(ds)
        if self.doi_chung == "shuffle":
            p = np.random.RandomState(42).permutation(len(ds))
            q = np.empty_like(p)
            q[p] = np.roll(p, 1)
            return [ds[j] for j in q]
        if self.doi_chung == "noedges":
            return [(n, _RONG[1], _RONG[2]) for n, _, _ in ds]
        return ds


def nap_do_thi(path, mac_dinh=None):
    dc = os.environ.get("OKG_CONTROL") or mac_dinh
    if dc not in (None, "empty", "shuffle", "noedges"):
        raise ValueError(f"unknown OKG_CONTROL: {dc}")
    return DoThi(path, dc)
