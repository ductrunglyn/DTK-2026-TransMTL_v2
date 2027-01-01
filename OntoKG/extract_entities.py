"""Named entities of every article body, extracted the same way for train, val and test.

The two NER backends and the merging rule of module 2 are used on the sentences of `content` only:
the title, the summary and the gold keyphrases are never read.

    python -m OntoKG.extract_entities --out data/graph/entities.pkl

Output: {article_id: [(surface, label), ...]} in order of first appearance.
"""
import argparse
import logging
import os
import pickle
import time
from multiprocessing import Pool

import pandas as pd

NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"
_M2 = None


def _khoi_tao():
    global _M2
    os.environ["OKG_DEVICE"] = "cpu"
    import torch
    torch.set_num_threads(1)
    logging.disable(logging.WARNING)
    from OntoKG import module2_ner_concept as m2
    _M2 = (m2, m2.Module2NerConceptExtractor(use_underthesea_ner=True, use_phobert_ner=False, use_phonlp=False,
                                             concept_embedding_model_name=None))


def _cau_va_uts(content):
    m2, ex = _M2
    cau = m2.split_sentences(m2.normalize_text(content))
    return cau, [ex._extract_underthesea_ner(s, i) for i, s in enumerate(cau)]


def _gop(mentions, ex):
    vi_tri = {}
    for m in mentions:
        vi_tri[m.norm_surface] = min(vi_tri.get(m.norm_surface, 10 ** 9), m.sentence_index)
    ra = ex._merge_ner_mentions(mentions)
    ra.sort(key=lambda e: vi_tri[e["norm_surface"]])
    return [(e["surface"], e["label"]) for e in ra if e["norm_surface"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/split")
    ap.add_argument("--out", default="data/graph/entities.pkl")
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    ids, texts = [], []
    for tap in ("train", "val", "test"):
        df = pd.read_csv(os.path.join(a.split_dir, f"{tap}.csv"), usecols=["article_id", "content"])
        if a.limit:
            df = df.head(a.limit)
        ids += [str(x) for x in df.article_id]
        texts += ["" if not isinstance(x, str) else x for x in df.content]
    assert len(set(ids)) == len(ids)

    t0 = time.time()
    with Pool(a.workers, initializer=_khoi_tao) as p:
        kq = []
        for i, r in enumerate(p.imap(_cau_va_uts, texts, chunksize=16), 1):
            kq.append(r)
            if i % 5000 == 0:
                print(f"[underthesea] {i}/{len(texts)} articles | {time.time() - t0:.0f} s", flush=True)
    print(f"[underthesea] done in {time.time() - t0:.0f} s", flush=True)

    import torch
    from transformers import pipeline
    from OntoKG import module2_ner_concept as m2
    ex = m2.Module2NerConceptExtractor(use_underthesea_ner=False, use_phobert_ner=False, use_phonlp=False,
                                       concept_embedding_model_name=None)
    ner = pipeline("token-classification", model=NER_MODEL, aggregation_strategy="simple", device=0,
                   torch_dtype=torch.float16)
    ner.tokenizer.model_max_length = 512
    cau = [(b, j, s) for b, (cs, _) in enumerate(kq) for j, s in enumerate(cs) if s]
    cau.sort(key=lambda x: -len(x[2]))
    t1 = time.time()
    dem = [[] for _ in ids]
    for k, preds in enumerate(ner((c[2] for c in cau), batch_size=a.batch)):
        b, j, _ = cau[k]
        for p_ in preds:
            surface = m2.normalize_text(p_.get("word", "").replace("_", " "))
            label = m2.normalize_ner_label(p_.get("entity_group", ""))
            if label not in m2.VALID_NER_LABELS or not surface:
                continue
            diem = float(p_.get("score", 0.0))
            dem[b].append(m2.NERMention(surface=surface, norm_surface=m2.normalize_key(surface), label=label,
                                        label_name=m2.NER_LABEL_MAP.get(label, label), confidence=diem,
                                        source="phobert", sentence_index=j, votes={label: diem}))
        if (k + 1) % 100000 == 0:
            print(f"[electra] {k + 1}/{len(cau)} sentences | {time.time() - t1:.0f} s", flush=True)
    print(f"[electra] done in {time.time() - t1:.0f} s", flush=True)

    ra = {i: _gop([m for ms in uts for m in ms] + dem[b], ex) for b, (i, (_, uts)) in enumerate(zip(ids, kq))}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(ra, f)
    n = [len(x) for x in ra.values()]
    print(f"DONE -> {a.out} | {len(ra)} articles, {sum(n) / len(n):.1f} entities per article", flush=True)


if __name__ == "__main__":
    main()
