"""Fine-tune one T5-family checkpoint on both tasks, told apart by an input prefix. Selected on validation Combined.

    python -m transmtl.train_plm --plm VietAI/vit5-base --seed 41 --out Results_Score/ViT5_seed41.pt
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from . import fast_t5
from .preprocessing import normalize_text, parse_keywords_field
from OntoKG.keyphrase_graph import khoa, tach
from OntoKG.light_selector import f1
from OntoKG.sentence_nodes import rouge_l

TIEN_TO = {"sum": "tom tat: ", "key": "tu khoa: "}
DICH = {"sum": 160, "key": 64}


def doc(tap, n=None):
    d = pd.read_csv(f"data/split/{tap}.csv", usecols=["content", "summary", "cleaned_keywords"], nrows=n).fillna("")
    ra = []
    for c, s, k in zip(d.content, d.summary, d.cleaned_keywords):
        ra.append((normalize_text(c), normalize_text(s), list(dict.fromkeys(x for x in map(khoa, parse_keywords_field(k)) if x))))
    return ra


class Mau(Dataset):
    def __init__(self, bai, tok, max_in, tac_vu=("sum", "key")):
        self.m = []
        for c, s, k in bai:
            for t, y in (("sum", s), ("key", " ; ".join(k))):
                if c and y and t in tac_vu:
                    self.m.append((tok(TIEN_TO[t] + c, max_length=max_in, truncation=True).input_ids, tok(text_target=y, max_length=DICH[t], truncation=True).input_ids))

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        return self.m[i]


def chia(b, ngan_sach):
    """One update of len(b) examples, cut into length-sorted micro-batches within a token budget."""
    b = sorted(b, key=lambda x: -len(x[0])); ra, lo = [], []
    for x in b:
        if lo and len(lo[0][0]) * (len(lo) + 1) > ngan_sach:
            ra.append(lo); lo = []
        lo.append(x)
    ra.append(lo)
    o = []
    for lo in ra:
        n, m = max(len(x[0]) for x in lo), max(len(x[1]) for x in lo)
        x, y = torch.zeros(len(lo), n, dtype=torch.long), torch.full((len(lo), m), -100)
        for i, (p, q) in enumerate(lo):
            x[i, :len(p)] = torch.tensor(p); y[i, :len(q)] = torch.tensor(q)
        o.append((x, y, len(lo) / len(b)))
    return o


@torch.no_grad()
def danh_gia(m, tok, va, max_in):
    m.eval(); ra = {}
    for t in TIEN_TO:
        nd = [TIEN_TO[t] + b[0] for b in va]; xep = sorted(range(len(nd)), key=lambda i: len(nd[i])); g = {}
        for n in range(0, len(xep), 32):
            ix = xep[n:n + 32]
            x = tok([nd[i] for i in ix], max_length=max_in, truncation=True, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m.generate(**x, max_length=DICH[t], num_beams=1, do_sample=False)
            g.update(zip(ix, tok.batch_decode(o, skip_special_tokens=True)))
        ra[t] = [g[i] for i in range(len(nd))]
    rl = float(np.mean([rouge_l(tach(p), tach(b[1])) for p, b in zip(ra["sum"], va)]))
    return rl, float(f1([{khoa(x) for x in p.split(";")} - {""} for p in ra["key"]], [set(b[2]) for b in va]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--update", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--budget", type=int, default=8192, help="input tokens per micro-batch")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-in", type=int, default=1024)
    ap.add_argument("--eval-limit", type=int, default=2000)
    ap.add_argument("--tasks", nargs="+", default=["sum", "key"])
    ap.add_argument("--hold-out", type=int, default=0, help="leave out this many training articles, the ones plm_beams --split train --limit draws")
    ap.add_argument("--resume", action="store_true", help="keep the optimizer state next to the checkpoint and continue from it")
    ap.add_argument("--freeze-bias", action="store_true")
    ap.add_argument("--time", type=int, default=0, help="stop after this many updates and report speed")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    fast_t5.bat(a.freeze_bias)
    tok = AutoTokenizer.from_pretrained(a.plm)
    m = AutoModelForSeq2SeqLM.from_pretrained(a.plm).float().cuda()
    m.config.use_cache = True
    bai = doc("train")
    if a.hold_out:
        bo = set(np.random.RandomState(0).permutation(len(bai))[:a.hold_out].tolist())
        bai = [b for i, b in enumerate(bai) if i not in bo]
    tr, va = Mau(bai, tok, a.max_in, a.tasks), doc("val", a.eval_limit)
    dl = DataLoader(tr, batch_size=a.update, shuffle=True, drop_last=True, num_workers=2, collate_fn=lambda b: chia(b, a.budget), persistent_workers=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01, fused=True)
    tong = len(dl) * a.epochs
    lich = get_linear_schedule_with_warmup(opt, int(0.06 * tong), tong)
    print(f"[data] {len(tr)} examples | {len(dl)} updates/epoch", flush=True)
    tot, ep_tot, ep0, n0, tiep = -1.0, 0, 1, 0, a.out + ".tiep"
    if a.resume and os.path.exists(tiep):
        z = torch.load(tiep, map_location="cuda", weights_only=False)
        m.load_state_dict(z["m"]); opt.load_state_dict(z["opt"]); lich.load_state_dict(z["lich"]); tot, ep_tot, ep0, n0 = z["o"]
        del z; torch.cuda.empty_cache(); print(f"[resume] epoch {ep0} after {n0} updates", flush=True)

    def luu(ep, n):
        torch.save({"m": m.state_dict(), "opt": opt.state_dict(), "lich": lich.state_dict(), "o": (tot, ep_tot, ep, n)}, tiep + "0"); os.replace(tiep + "0", tiep)

    def lo_epoch(ep, n):
        if not a.resume:
            return dl
        x = np.random.RandomState(a.seed * 100 + ep).permutation(len(tr))[:len(dl) * a.update].reshape(-1, a.update)[n:]
        return DataLoader(tr, batch_sampler=x.tolist(), num_workers=2, collate_fn=lambda b: chia(b, a.budget))
    for ep in range(ep0, a.epochs + 1):
        m.train(); t0, s = time.time(), []
        for n, lo in enumerate(lo_epoch(ep, n0), n0 + 1):
            for x, y, w in lo:
                x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l = m(input_ids=x, attention_mask=(x != 0).long(), labels=y, use_cache=False).loss
                (l * w).backward(); s.append(l.detach() * w)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); lich.step(); opt.zero_grad(set_to_none=True)
            if n % (50 if a.time else 400) == 0 or n == a.time:
                print(f"  epoch {ep} {n}/{len(dl)} | loss {torch.stack(s).sum().item() / n:.4f} | {time.time() - t0:.0f} s | {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if n == a.time:
                return
            if a.resume and n % 250 == 0:
                luu(ep, n)
        t1, n0 = time.time(), 0
        rl, f = danh_gia(m, tok, va, a.max_in); c = (rl + f) / 2
        print(f"epoch {ep} | loss {torch.stack(s).sum().item() / len(dl):.4f} | val R-L {rl:.4f} F1 {f:.4f} Combined {c:.4f} | train {t1 - t0:.0f} s, eval {time.time() - t1:.0f} s", flush=True)
        if c > tot:
            tot, ep_tot = c, ep
            torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, "epoch": ep, "val": (rl, f, c), "args": vars(a)}, a.out)
        elif ep - ep_tot >= a.patience:
            break
        if a.resume:
            luu(ep + 1, 0)
    print(f"BEST {a.out} Combined {tot:.4f} epoch {ep_tot}", flush=True)


if __name__ == "__main__":
    main()
