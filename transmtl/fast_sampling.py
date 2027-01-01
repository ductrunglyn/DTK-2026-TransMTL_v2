"""Sampling from the summary decoder with cached attention; the samples of an article share its source keys and values."""
import math

import torch


class Buoc:
    """One decoding step at a time for K sequences per article; returns log p(next token), (B * K, V)."""

    def __init__(self, model, enc, pm, src, K):
        self.m, self.enc, self.K, self.t = model, enc, K, 0
        self.dec, self.proj, self.gate = model._thanh_phan("sum")
        self.src = src.clamp(0, model.vocab_size - 1).repeat_interleave(K, 0)
        self.che = pm
        self.cheo = [(l.mha2.split_heads(l.mha2.Wk(enc)), l.mha2.split_heads(l.mha2.Wv(enc))) for l in self.dec.layers]
        self.tu = [None] * len(self.dec.layers)

    @staticmethod
    def _chu_y(a, q, k, v, che=None):
        s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(a.depth)
        w = torch.softmax(s if che is None else s.masked_fill(che, -1e9), -1)
        return torch.matmul(w, v), w

    def __call__(self, tok):
        m, B, K = self.m, self.enc.size(0), self.K
        e = m.embedding(tok)[:, None] * math.sqrt(m.d_model) + m.pos_encoding.pe[:, self.t:self.t + 1]
        self.t += 1; x = e
        for i, l in enumerate(self.dec.layers):
            a = l.mha1; k, v = a.split_heads(a.Wk(x)), a.split_heads(a.Wv(x))
            if self.tu[i] is not None:
                k, v = torch.cat([self.tu[i][0], k], 2), torch.cat([self.tu[i][1], v], 2)
            self.tu[i] = (k, v)
            o, _ = self._chu_y(a, a.split_heads(a.Wq(x)), k, v)
            x = l.ln1(x + a.out(o.transpose(1, 2).reshape(B * K, 1, -1)))
            a = l.mha2; q = a.Wq(x).view(B, K, a.num_heads, a.depth).transpose(1, 2)
            o, w = self._chu_y(a, q, *self.cheo[i], self.che)
            x = l.ln2(x + a.out(o.transpose(1, 2).reshape(B * K, 1, -1)))
            x = l.ln3(x + l.ffn(x))
        h, w = self.dec.ln_final(x), w.mean(1)
        p = self.gate(h, torch.bmm(w, self.enc).reshape(B * K, 1, -1), e).float()[:, 0]
        q = torch.softmax(self.proj(h).float(), -1)[:, 0] * p
        q.scatter_add_(1, self.src, (1.0 - p) * w.float().reshape(B * K, -1))
        return torch.log(q.clamp(min=1e-9))


def lay_mau(model, inp, K, T, p, max_len=80, kiem_tra=False):
    model.eval()
    enc, _, pm, E = model._ma_hoa(inp, None)
    B, eos, buoc = inp.size(0), model.sep_idx, Buoc(model, enc, pm, inp, K)
    seq = torch.full((B * K, 1), model.cls_idx, dtype=torch.long, device=inp.device)
    tong, dai, xong = torch.zeros(B * K, device=inp.device), torch.zeros(B * K, device=inp.device), torch.zeros(B * K, dtype=torch.bool, device=inp.device)
    lech = 0.0
    for _ in range(max_len):
        lp = buoc(seq[:, -1])
        if kiem_tra:
            goc = model._log_prob_buoc("sum", seq, enc.repeat_interleave(K, 0), pm.repeat_interleave(K, 0), inp.repeat_interleave(K, 0), None).float()
            lech = max(lech, float((lp.exp() - goc.exp()).abs().max()))
        q, j = torch.softmax(lp / T, -1).topk(1000, -1)
        q = q.masked_fill(q.cumsum(-1) - q > p, 0.0)
        t = j.gather(1, torch.multinomial(q, 1)).squeeze(1).masked_fill(xong, eos)
        tong += lp.gather(1, t[:, None]).squeeze(1).masked_fill(xong, 0.0); dai += (~xong).float()
        xong |= t == eos; seq = torch.cat([seq, t[:, None]], 1)
        if xong.all():
            break
    if kiem_tra:
        print("largest probability difference", lech, flush=True)
    ra = [[] for _ in range(B)]
    for r, (s, d, x) in enumerate(zip(tong.tolist(), dai.tolist(), seq[:, 1:].tolist())):
        ra[r // K].append((s / max(d, 1), s, x[:x.index(eos)] if eos in x else x))
    return ra
