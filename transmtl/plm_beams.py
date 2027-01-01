"""Best K summary and keyphrase hypotheses of a fine-tuned multi-task T5 model, in the format of the OntoKG scorer."""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

from . import fast_t5
from .preprocessing import normalize_text

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--plm", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--split", choices=["train", "val", "test"], required=True)
ap.add_argument("--task", choices=["sum", "key"], required=True)
ap.add_argument("--beam", type=int, default=8)
ap.add_argument("--budget", type=int, default=16000, help="input tokens per batch")
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--sample", type=int, default=0, help="draw this many samples instead of beams")
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--limit", type=int, default=0, help="use only this many randomly drawn articles")
ap.add_argument("--gpu-fraction", type=float, default=1.0)
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(a.gpu_fraction)
fast_t5.bat()
tok = AutoTokenizer.from_pretrained(a.plm)
m = AutoModelForSeq2SeqLM.from_config(AutoConfig.from_pretrained(a.plm))
m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
m = m.to("cuda", dtype=torch.bfloat16).eval()
d = pd.read_csv(f"data/split/{a.split}.csv", usecols=["article_id", "content"])
if a.limit:
    d = d.iloc[sorted(np.random.RandomState(0).permutation(len(d))[:a.limit])]
nd = [{"sum": "tom tat: ", "key": "tu khoa: "}[a.task] + normalize_text(c) for c in d.content.fillna("").astype(str)]
ma = tok(nd, max_length=1024, truncation=True).input_ids
loai, kieu = "tt" if a.task == "sum" else "tk", "mau" if a.sample else "beam"
ra_tep = f"Results_Score/du_doan/{a.tag}_{kieu}{loai}_K{a.sample or a.beam}_{a.split}.pkl"
ra = pickle.load(open(ra_tep + ".phan", "rb")) if os.path.exists(ra_tep + ".phan") else {}
xep, lo = [i for i in sorted(range(len(nd)), key=lambda i: -len(ma[i])) if i not in ra], []
while xep:
    n = max(1, min(a.batch, a.budget // len(ma[xep[0]])))
    lo.append(xep[:n]); xep = xep[n:]
t0 = time.time()
gh = dict(max_new_tokens=64) if a.task == "key" else dict(max_new_tokens=80) if a.sample else dict(max_new_tokens=160, no_repeat_ngram_size=3)
K = a.sample or a.beam
fast_t5.nhom(K)
with torch.no_grad():
    for n, ix in enumerate(lo):
        x = tok.pad({"input_ids": [ma[i] for i in ix]}, return_tensors="pt").to("cuda")
        if a.sample:
            torch.manual_seed(ix[0])
            o = m.generate(**x, do_sample=True, temperature=a.temperature, top_p=a.top_p, num_return_sequences=a.sample, return_dict_in_generate=True, **gh)
        else:
            o = m.generate(**x, num_beams=a.beam, num_return_sequences=a.beam, length_penalty=1.0, early_stopping=True, output_scores=True, return_dict_in_generate=True, **gh)
        g = tok.batch_decode(o.sequences, skip_special_tokens=True)
        dai = (o.sequences[:, 1:] != tok.pad_token_id).sum(1)
        if a.sample:
            y = o.sequences[:, 1:]; e = m.get_encoder()(**x).last_hidden_state; q = []
            for z in range(len(ix)):
                r = slice(z * K, (z + 1) * K)
                l = m(encoder_outputs=(e[z:z + 1].expand(K, -1, -1),), attention_mask=x.attention_mask[z:z + 1].expand(K, -1), decoder_input_ids=o.sequences[r, :-1]).logits.float()
                q.append((torch.log_softmax(l, -1).gather(-1, y[r, :, None]).squeeze(-1) * (y[r] != 0)).sum(1))
            sc = (torch.cat(q) / dai.clamp(min=1)).tolist()
        else:
            sc = o.sequences_scores.tolist()
        dai = dai.tolist()
        for r, i in enumerate(ix):
            h = []
            for b in range(r * K, (r + 1) * K):
                s, y = sc[b], g[b].strip()
                if a.task == "key":
                    y = list(dict.fromkeys(c.strip() for c in y.split(";") if c.strip()))
                h.append((s, s * dai[b], y))
            ra[i] = h
        if n % 20 == 19:
            pickle.dump(ra, open(ra_tep + ".tam", "wb")); os.replace(ra_tep + ".tam", ra_tep + ".phan")
        if n % 10 == 0:
            print(f"{len(ra)}/{len(nd)} | {time.time() - t0:.0f} s", flush=True)
pickle.dump({"article_id": d.article_id.tolist(), "hs": [ra[i] for i in range(len(nd))]}, open(ra_tep, "wb"))
if os.path.exists(ra_tep + ".phan"):
    os.remove(ra_tep + ".phan")
print("DONE", a.tag, a.split, a.task, f"{time.time() - t0:.0f} s", flush=True)
