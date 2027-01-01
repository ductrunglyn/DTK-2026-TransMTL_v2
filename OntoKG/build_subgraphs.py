"""Subgraph of every article, built the same way for train, val and test.

Graph   : entities, concepts (gold keyphrases of training articles) and semantic relations contributed by
          the TRAINING articles only.
Nodes   : entities of the article body (extract_entities.py) and concepts whose surface form occurs in the
          body, kept when the graph knows them from other articles: at least MIN_DOCS training articles, or
          one if the entity is linked to Wikidata. A concept must also be a gold keyphrase in at least
          MIN_KEYPHRASENESS of the training articles that contain it, which removes everyday words.
Edges   : semantic relations (confidence >= MIN_EDGE_CONF) between these nodes.
Leave-one-out: what a training article contributed itself is ignored when its own subgraph is built, so a
          training subgraph carries no more information about its labels than a test subgraph.

    python -m OntoKG.build_subgraphs --out data/graph/subgraphs.pt
"""
import argparse
import collections
import json
import os
import pickle
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from OntoKG.module3_entity_linking import load_alias_map, normalize_key
from OntoKG.module9_local_retrieval import MIN_EDGE_CONF, RELATION_TO_ID
from transmtl.preprocessing import parse_keywords_field

MIN_DOCS = 2
MIN_KEYPHRASENESS = 0.01
WIKIDATA = "http://www.wikidata.org/entity/"
TU = re.compile(r"\w+", re.UNICODE)
_TRAIN = None
_ALIAS = None


def _khoa(surface):
    k = normalize_key(surface)
    return normalize_key(_ALIAS[k]) if k in _ALIAS else k


def _am_tiet(s):
    return tuple(TU.findall(normalize_key(s)))


def _cum_trong_bai(args):
    i, content, dai = args
    tu = _am_tiet(content if isinstance(content, str) else "")
    return i, {tu[p:p + L] for p in range(len(tu)) for L in range(1, dai + 1) if tu[p:p + L] in _KHOA}


_KHOA = None


def _khoi_tao_khoa(khoa):
    global _KHOA
    _KHOA = khoa


def _khoi_tao(train_ids, alias):
    global _TRAIN, _ALIAS
    _TRAIN, _ALIAS = train_ids, alias


def _doc_doan(args):
    path, a, b = args
    ra = []
    with open(path, "rb") as f:
        f.seek(a)
        if a:
            f.readline()
        while f.tell() <= b:
            line = f.readline()
            if not line:
                break
            m = re.match(rb'\{"article_id": "([^"]+)"', line[:200])
            if m and m.group(1).decode() not in _TRAIN:
                continue
            r = json.loads(line)
            if r["article_id"] not in _TRAIN:
                continue
            ent = {(_khoa(e["surface"]), e["uri"]) for e in r["ner_entities"] if e.get("uri")}
            con = {(_am_tiet(c["concept"]), c["uri"]) for c in r["concept_mentions"]
                   if c.get("uri") and c.get("source") == "cleaned_keywords"}
            ra.append((r["article_id"], sorted(ent), sorted(con)))
    return ra


def doc_dong_gop(path, train_ids, alias, workers, cache):
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    size = os.path.getsize(path)
    moc = np.linspace(0, size, workers * 8 + 1).astype(np.int64).tolist()
    viec = [(path, moc[i], moc[i + 1]) for i in range(len(moc) - 1)]
    with Pool(workers, initializer=_khoi_tao, initargs=(train_ids, alias)) as p:
        ra = [x for ds in p.imap_unordered(_doc_doan, viec) for x in ds]
    assert len(ra) == len({x[0] for x in ra})
    pickle.dump(ra, open(cache, "wb"))
    return ra


def doc_quan_he(path, train_ids):
    bo = collections.defaultdict(set)
    ten = tuple(f'"relation": "{r}"' for r in RELATION_TO_ID)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not any(t in line for t in ten):
                continue
            t = json.loads(line)
            if (t["relation"] in RELATION_TO_ID and t["article_id"] in train_ids
                    and float(t.get("confidence", 1.0)) >= MIN_EDGE_CONF):
                bo[(t["head_uri"], RELATION_TO_ID[t["relation"]], t["tail_uri"])].add(t["article_id"])
    return bo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/split")
    ap.add_argument("--graph-dir", default="data/graph")
    ap.add_argument("--entities", default="data/graph/entities.pkl")
    ap.add_argument("--out", default="data/graph/subgraphs.pt")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    global _ALIAS
    _ALIAS = load_alias_map(os.path.join(os.path.dirname(__file__), "aliases.json"))
    df = {t: pd.read_csv(os.path.join(a.split_dir, f"{t}.csv")) for t in ("train", "val", "test")}
    train_ids = {str(x) for x in df["train"].article_id}

    dong_gop = doc_dong_gop(os.path.join(a.graph_dir, "module3_entity_linked.jsonl"), train_ids, _ALIAS, a.workers,
                            os.path.join(a.graph_dir, "train_mentions.pkl"))
    assert {x[0] for x in dong_gop} == train_ids
    print(f"[graph] {len(dong_gop)} training articles read | {time.time() - t0:.0f} s", flush=True)
    canh = doc_quan_he(os.path.join(a.graph_dir, "module4_triples.jsonl"), train_ids)
    print(f"[graph] {len(canh)} semantic edges | {time.time() - t0:.0f} s", flush=True)

    uri_bai = collections.defaultdict(set)
    be_mat = collections.defaultdict(lambda: collections.defaultdict(set))
    khai_niem = collections.defaultdict(lambda: collections.defaultdict(set))
    for i, ent, con in dong_gop:
        for k, u in ent:
            uri_bai[u].add(i); be_mat[k][u].add(i)
        for k, u in con:
            uri_bai[u].add(i); khai_niem[k][u].add(i)
    be_mat = {k: max(v.items(), key=lambda x: (len(x[1]), x[0])) for k, v in be_mat.items()}
    khai_niem = {k: max(v.items(), key=lambda x: (len(x[1]), x[0])) for k, v in khai_niem.items()
                 if k and len("".join(k)) >= 2 and max(len(b) for b in v.values()) >= MIN_DOCS}
    dai_nhat = max(len(k) for k in khai_niem)
    bai_chua = {k: set(v[1]) for k, v in khai_niem.items()}
    with Pool(a.workers, initializer=_khoi_tao_khoa, initargs=(set(khai_niem),)) as p:
        viec = [(str(i), c, dai_nhat) for i, c in zip(df["train"].article_id, df["train"].content)]
        for i, cum in p.imap_unordered(_cum_trong_bai, viec, chunksize=64):
            for k in cum:
                bai_chua[k].add(i)
    print(f"[graph] {len(khai_niem)} concepts, {len(be_mat)} entity surface forms | {time.time() - t0:.0f} s", flush=True)
    di = collections.defaultdict(list)
    for (h, r, t), bai in canh.items():
        di[h].append((t, r, bai))

    def la_khai_niem(cum, i):
        c = khai_niem.get(cum)
        if c is None or c[0] not in uri_idx:
            return None
        n = len(c[1]) - (i in c[1])
        if n < MIN_DOCS or n < MIN_KEYPHRASENESS * (len(bai_chua[cum]) - (i in bai_chua[cum])):
            return None
        return c[0]

    def tin_cay(u, i):
        b = uri_bai.get(u, ())
        n = len(b) - (i in b)
        return n >= MIN_DOCS or (n >= 1 and u.startswith(WIKIDATA))

    uri_idx = json.load(open(os.path.join(a.graph_dir, "kge", "entity_to_idx.json"), encoding="utf-8"))
    thuc_the = pickle.load(open(a.entities, "rb"))
    id_nut, bai_ra, thong_ke = {}, {}, {}
    for tap, d in df.items():
        so_nut, so_kn, so_canh, trong, vang_co, vang = [], [], [], 0, 0, 0
        for i, content, kws in zip(d.article_id.astype(str), d.content, d.cleaned_keywords):
            nut, ten = [], set()
            for s, _ in thuc_the[i]:
                k = _khoa(s)
                if k not in be_mat:
                    continue
                u, b = be_mat[k]
                if len(b) - (i in b) >= 1 and tin_cay(u, i) and u in uri_idx and u not in nut:
                    nut.append(u); ten.add(_am_tiet(k))
            n_tt = len(nut)
            tu = _am_tiet(content if isinstance(content, str) else "")
            p = 0
            while p < len(tu):
                for L in range(min(dai_nhat, len(tu) - p), 0, -1):
                    u = la_khai_niem(tu[p:p + L], i)
                    if u is None:
                        continue
                    if u not in nut:
                        nut.append(u)
                    ten.add(tu[p:p + L])
                    p += L - 1
                    break
                p += 1
            vt = {u: n for n, u in enumerate(nut)}
            e = [(vt[u], vt[t], r) for u in nut for t, r, b in di.get(u, ()) if t in vt and len(b) - (i in b) >= 1]
            bai_ra[i] = (np.array([id_nut.setdefault(u, len(id_nut)) for u in nut], dtype=np.int64),
                         np.array([x[:2] for x in e], dtype=np.int64).reshape(-1, 2).T,
                         np.array([x[2] for x in e], dtype=np.int64))
            so_nut.append(len(nut)); so_kn.append(len(nut) - n_tt); so_canh.append(len(e)); trong += not nut
            g = {_am_tiet(x) for x in parse_keywords_field(kws)} - {()}
            vang += len(g); vang_co += len(g & ten)
        thong_ke[tap] = {"bai": len(d), "nut_TB": float(np.mean(so_nut)), "trong_do_khai_niem": float(np.mean(so_kn)), "nut_p95": float(np.percentile(so_nut, 95)),
                         "nut_max": int(max(so_nut)), "canh_TB": float(np.mean(so_canh)), "bai_khong_nut": int(trong),
                         "ty_le_tu_khoa_vang_la_nut": vang_co / max(vang, 1)}
        print(f"[{tap}] {thong_ke[tap]} | {time.time() - t0:.0f} s", flush=True)

    emb = torch.load(os.path.join(a.graph_dir, "kge", "entity_embeddings.pt"), map_location="cpu", mmap=True)
    x = emb[torch.tensor([uri_idx[u] for u in id_nut])].float()
    assert torch.isfinite(x).all()
    print(f"[features] {tuple(x.shape)} | norm mean {x.norm(dim=1).mean():.2f} | zero rows {(x.norm(dim=1) == 0).sum()}", flush=True)
    torch.save({"x": x.half(), "uris": list(id_nut), "articles": bai_ra, "num_relations": len(RELATION_TO_ID),
                "thong_ke": thong_ke}, a.out)
    json.dump(thong_ke, open(a.out.replace(".pt", "_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"DONE -> {a.out} | {os.path.getsize(a.out) / 1e6:.0f} MB | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
