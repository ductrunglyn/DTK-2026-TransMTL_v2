"""Log-likelihood of a linear-chain CRF (torchcrf parameters), same value as CRF.forward(reduction="token_mean").

The partition function is a product of T - 1 matrices in the log semiring. The product is taken pairwise,
so it needs log2(T) batched operations instead of T - 1 sequential ones.
"""
import torch

AM = -1e4


def crf_token_mean(crf, emissions, tags, mask):
    B, T, K = emissions.shape
    e = emissions.gather(2, tags.unsqueeze(2)).squeeze(2)
    cuoi = tags.gather(1, (mask.long().sum(1) - 1).unsqueeze(1)).squeeze(1)
    tu = (crf.start_transitions[tags[:, 0]] + e[:, 0] + crf.end_transitions[cuoi]
          + ((crf.transitions[tags[:, :-1], tags[:, 1:]] + e[:, 1:]) * mask[:, 1:].float()).sum(1))
    don_vi = torch.full((K, K), AM, device=emissions.device, dtype=emissions.dtype).fill_diagonal_(0.0)
    dau = crf.start_transitions + emissions[:, 0]
    if T == 1:
        mau = torch.logsumexp(dau + crf.end_transitions, dim=1)
    else:
        M = torch.where(mask[:, 1:, None, None], crf.transitions + emissions[:, 1:, None, :], don_vi)
        while M.size(1) > 1:
            if M.size(1) % 2:
                M = torch.cat([M, don_vi.expand(B, 1, K, K)], dim=1)
            M = torch.logsumexp(M[:, 0::2].unsqueeze(-1) + M[:, 1::2].unsqueeze(-3), dim=-2)
        mau = torch.logsumexp(dau.unsqueeze(2) + M[:, 0] + crf.end_transitions, dim=(1, 2))
    return (tu - mau).sum() / mask.float().sum()
