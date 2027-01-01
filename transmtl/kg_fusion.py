"""Layers that inject OntoKG into TransMTL: graph encoder (R-GCN + GATv2) and two gated fusions."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, RGCNConv


class GraphEncoder(nn.Module):
    """Linear(768 -> d) -> R-GCN x 2 (per relation type) -> GATv2 on the subgraphs of a batch.

    nodes: (B, N) row of every node in the feature table, -1 = padding
    edge_index: (2, E) positions in the flattened (B * N) batch; edge_type: (E,)
    Returns E_kg (B, N, d) and the padding mask (B, N). An article without nodes keeps one unmasked zero slot.
    """

    def __init__(self, features, d_model, num_relations, num_bases=4, dropout=0.1):
        super().__init__()
        self.register_buffer("features", features.float(), persistent=False)
        self.proj = nn.Linear(features.size(1), d_model)
        self.rgcn1 = RGCNConv(d_model, d_model, num_relations, num_bases=num_bases)
        self.rgcn2 = RGCNConv(d_model, d_model, num_relations, num_bases=num_bases)
        self.gat = GATv2Conv(d_model, d_model, heads=1, concat=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, kg):
        nodes, edge_index, edge_type = kg
        B, N = nodes.shape
        with torch.autocast(nodes.device.type, enabled=False):
            co = nodes.view(-1) >= 0
            h0 = self.proj(self.features[nodes.view(-1).clamp(min=0)])
            h = h0
            if edge_index.size(1) > 0:
                h = self.dropout(F.relu(self.rgcn1(h, edge_index, edge_type)))
                h = F.relu(self.rgcn2(h, edge_index, edge_type))
                h = self.gat(h, edge_index)
                co_canh = torch.zeros(B, dtype=torch.bool, device=nodes.device)
                co_canh[edge_index[0] // N] = True
                h = torch.where(co_canh.repeat_interleave(N).unsqueeze(1), h, h0)
            h = self.dropout(h) * co.unsqueeze(1)
        mask = nodes < 0
        mask[:, 0] = False
        return h.view(B, N, -1), mask


class GatedFusion(nn.Module):
    """Cross-attention from the text states H to the entity states E, added through a sigmoid gate."""

    def __init__(self, d_model, num_heads=4, dropout=0.1, gate_bias=-1.5, norm=False):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(d_model * 2, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias)
        self.norm = nn.LayerNorm(d_model) if norm else nn.Identity()
        self.cong = [0.0, 0]

    def lay_cong(self):
        tb = float(self.cong[0]) / max(self.cong[1], 1)
        self.cong = [0.0, 0]
        return tb

    def forward(self, H, E, mask):
        a, _ = self.cross_attn(H, E, E, key_padding_mask=mask, need_weights=False)
        g = torch.sigmoid(self.gate(torch.cat([H, a], dim=-1)))
        if not self.training:
            self.cong = [self.cong[0] + g.detach().float().mean(), self.cong[1] + 1]
        return self.norm(H + g * a)


def gop_kg(do_thi):
    """Pad the node lists of a batch and shift the edges to the flattened (B * N) positions."""
    N = max(1, max(len(g[0]) for g in do_thi))
    nodes = torch.full((len(do_thi), N), -1, dtype=torch.long)
    canh, loai = [], []
    for b, (n, e, r) in enumerate(do_thi):
        nodes[b, :len(n)] = torch.as_tensor(n)
        canh.append(torch.as_tensor(e) + b * N)
        loai.append(torch.as_tensor(r))
    return nodes, torch.cat(canh, dim=1), torch.cat(loai)


def lap_kg(E_kg, mask, k):
    return E_kg.repeat_interleave(k, 0), mask.repeat_interleave(k, 0)


def len_thiet_bi(kg, device):
    return None if kg is None else tuple(x.to(device, non_blocking=True) for x in kg)
