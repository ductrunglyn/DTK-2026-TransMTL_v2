"""Test-set tables of TransMTL++: the base model, the full system and every ablation that has predictions.

    python -m transmtl.evaluate_test --seeds 42 41 43

Keyphrases are NFC-normalised and matched exactly; a phrase is present when its syllables occur in the article.
ROUGE is computed on syllables and averaged over articles. Combined = (ROUGE-L + keyphrase F1) / 2.
Confidence intervals come from a paired bootstrap over articles (2,000 resamples).
Reads <runs dir>/du_doan, writes <runs dir>/evaluation.md and <runs dir>/evaluation.json.
"""
import argparse
import json
import os
import pickle
import unicodedata
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import paths
from .evaluation import normalize_phrase, tach_tu_xet_co_mat, tao_rouge_scorer
from .preprocessing import parse_keywords_field

BASE, FULL = "TransMTL (no OntoKG)", "TransMTL++"
ABLATIONS = [("full+b8", "8 beams only, no samples"), ("no_onto", "no ontology"),
             ("full_freq", "frequent phrases instead of the ontology"), ("no_graph", "no graph, text only"),
             ("no_concept_nodes", "no concept nodes"), ("no_cross", "no sentence-keyphrase edges"), ("no_edges", "no edges"),
             ("full_no_spans1", "no phrase context"), ("kp_only", "trained on keyphrases only"), ("sum_only", "trained on sentences only"),
             ("full_nf", "no fold separation")]
ROUGES = ("rouge1", "rouge2", "rougeL")
METRICS = ("ROUGE-1", "ROUGE-2", "ROUGE-L", "P", "R", "F1", "Combined", "F1 present", "F1 absent", "F1 seen", "F1 unseen")


def phrase(x):
    return normalize_phrase(unicodedata.normalize("NFC", str(x)))


def phrases(xs):
    return {phrase(x) for x in (xs or []) if str(x).strip()}


def padded(text):
    return " " + " ".join(tach_tu_xet_co_mat(text)) + " "


def in_text(p, source):
    t = padded(p)
    return len(t) > 2 and t in source


def counts(pred, gold, source, seen):
    """matches, predicted, gold for all | present | absent | seen in training | unseen"""
    out = []
    parts = (lambda p: True, lambda p: in_text(p, source), lambda p: not in_text(p, source), lambda p: p in seen, lambda p: p not in seen)
    for part in parts:
        p, g = {x for x in pred if part(x)}, {x for x in gold if part(x)}
        out += [len(p & g), len(p), len(g)]
    return out


def f1(c):
    return 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)


_SCORER = None


def _rouge(pair):
    global _SCORER
    _SCORER = _SCORER or tao_rouge_scorer(list(ROUGES))
    s = _SCORER.score(pair[0], pair[1] or "")
    return [s[k].fmeasure for k in ROUGES]


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predictions(folder, name, run):
    """Summaries and keyphrases of one system; run None is the base model."""
    if run is None:
        s, k = (load(f"{folder}/{name}_beam{x}_K8_test.pkl")["hs"] for x in ("tt", "tk"))
        return None, [h[0][2] for h in s], [h[0][2] for h in k]
    run, _, suffix = run.partition("+")
    s = load(f"{folder}/{name}_two_{run}_test_tt{'_' + suffix if suffix else ''}.pkl")
    k = load(f"{folder}/{name}_two_{run}_test.pkl")
    ids = [str(i) for i in s["article_id"]]
    assert ids == [str(i) for i in k["article_id"]]
    return ids, s["pred_sum"], k["pred_kws"]


def scores(rouge, c):
    t = c.sum(0).reshape(5, 3).astype(float)
    r = dict(zip(METRICS, rouge.mean(0)))
    r["P"], r["R"] = t[0, 0] / max(t[0, 1], 1), t[0, 0] / max(t[0, 2], 1)
    r["F1"], r["F1 present"], r["F1 absent"], r["F1 seen"], r["F1 unseen"] = (float(x) for x in f1(t))
    r["Combined"] = (r["ROUGE-L"] + r["F1"]) / 2
    return {k: float(r[k]) for k in METRICS}


def resampled(W, rouge, c):
    rl, kp = W @ rouge[:, 2] / len(c), f1(W @ c[:, :3])
    return {"ROUGE-L": rl, "F1": kp, "Combined": (rl + kp) / 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 41, 43])
    ap.add_argument("--name", default="Baseline_seed{}", help="run name of the base model, {} is the seed")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(paths.RUNS_DIR, "evaluation"))
    a = ap.parse_args()
    folder = os.path.join(paths.RUNS_DIR, "du_doan")
    test = pd.read_csv(os.path.join(paths.SPLIT_DIR, "test.csv"), usecols=["article_id", "content", "summary", "cleaned_keywords"])
    train = pd.read_csv(os.path.join(paths.SPLIT_DIR, "train.csv"), usecols=["cleaned_keywords"])
    ids, n = [str(i) for i in test.article_id], len(test)
    source = [padded(str(x)) for x in test.content]
    gold = [phrases(parse_keywords_field(x)) for x in test.cleaned_keywords]
    seen = {phrase(x) for v in train.cleaned_keywords for x in parse_keywords_field(v)}
    rng = np.random.RandomState(42)
    W = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(2000)]).astype(float)
    result, sample = {}, {}
    with Pool(a.jobs) as pool:
        for run, title in [(None, BASE), ("full", FULL), *ABLATIONS]:
            for s in a.seeds:
                name = a.name.format(s)
                if run is None:
                    ref = load(f"{folder}/{name}_test_fkd_giai_ma_tt.pkl")
                    assert [str(i) for i in ref["article_id"]] == ids, "test.csv and the predictions are in different order"
                try:
                    order, summ, keys = predictions(folder, name, run)
                except FileNotFoundError:
                    continue
                assert order in (None, ids) and len(summ) == n
                rouge = np.array(pool.map(_rouge, zip(ref["ref_sum"], summ), chunksize=200))
                c = np.array([counts(phrases(k), g, t, seen) for k, g, t in zip(keys, gold, source)])
                result.setdefault(title, {})[s], sample[title, s] = scores(rouge, c), resampled(W, rouge, c)
                print(f"{title} | seed {s} | " + " ".join(f"{k} {result[title][s][k]:.4f}" for k in ("ROUGE-L", "F1", "Combined")), flush=True)

    def difference(x, y):
        out = {}
        for k in ("ROUGE-L", "F1", "Combined"):
            out[k] = {}
            for s in a.seeds:
                if (x, s) in sample and (y, s) in sample:
                    lo, hi = np.percentile(sample[x, s][k] - sample[y, s][k], [2.5, 97.5])
                    out[k][s] = [result[x][s][k] - result[y][s][k], float(lo), float(hi)]
        return out

    def cell(v):
        return f"{np.mean(v):.4f}" + (f" ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else "")

    lines = ["# Test results", "", f"{n} articles, seeds {', '.join(map(str, a.seeds))}, mean ± standard deviation.", "",
             "| System | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    lines += [f"| {t} | " + " | ".join(cell([r[k] for r in v.values()]) for k in METRICS) + " |" for t, v in result.items()]
    diff = {t: difference(FULL, t) for t in result if t != FULL} if FULL in result else {}
    lines += ["", f"## {FULL} minus each system", "", "In parentheses: seeds whose 95% confidence interval excludes zero.", "",
              "| System | ROUGE-L | F1 | Combined |", "|---|---|---|---|"]
    for t, d in diff.items():
        lines.append(f"| {t} | " + " | ".join(f"{np.mean([x[0] for x in v.values()]):+.4f} ({sum(x[1] > 0 or x[2] < 0 for x in v.values())}/{len(v)})" for v in d.values()) + " |")
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"scores": result, "differences": diff}, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
