"""T5 attention through scaled_dot_product_attention; same outputs as the library version up to rounding.

Beam search keeps every beam inside its article, so the cross-attention cache is identical across beams and is not reordered.
"""
import torch
import torch.nn.functional as F
from transformers.cache_utils import EncoderDecoderCache
from transformers.models.t5 import modeling_t5

DONG_BANG = False
NHOM = 1


def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None, past_key_values=None, layer_head_mask=None,
            query_length=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
    B, n = hidden_states.shape[:2]
    cheo = key_value_states is not None
    chia = lambda x: x.reshape(x.shape[0], -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
    q = chia(self.q(hidden_states))
    da_co, bo = False, past_key_values
    if isinstance(past_key_values, EncoderDecoderCache):
        da_co = past_key_values.is_updated.get(self.layer_idx)
        bo = past_key_values.cross_attention_cache if cheo else past_key_values.self_attention_cache
    if cheo and past_key_values is not None and da_co:
        k, v = bo.layers[self.layer_idx].keys, bo.layers[self.layer_idx].values
    else:
        x = key_value_states[::NHOM] if cheo else hidden_states
        k, v = chia(self.k(x)), chia(self.v(x))
        if past_key_values is not None:
            k, v = bo.update(k, v, self.layer_idx, {"cache_position": None if cheo else cache_position})
            if cheo and isinstance(past_key_values, EncoderDecoderCache):
                past_key_values.is_updated[self.layer_idx] = True
    if position_bias is None:
        m = k.shape[-2]
        dai = query_length if query_length is not None else cache_position[-1] + 1
        if self.has_relative_attention_bias:
            position_bias = self.compute_bias(dai, m, device=q.device, cache_position=cache_position)[:, :, -n:, :].contiguous()
        else:
            position_bias = torch.zeros((1, self.n_heads, n, m), device=q.device, dtype=q.dtype)
        if mask is not None:
            position_bias = (position_bias + mask[:, :, :, :m]).contiguous()
    if cheo and NHOM > 1:
        q = q.reshape(B // NHOM, NHOM, self.n_heads, n, -1).transpose(1, 2).reshape(B // NHOM, self.n_heads, NHOM * n, -1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=position_bias[::NHOM, :1, :1] == 0, scale=1.0)
        y = y.reshape(B // NHOM, self.n_heads, NHOM, n, -1).transpose(1, 2).reshape(B, self.n_heads, n, -1)
        return self.o(y.transpose(1, 2).reshape(B, -1, self.inner_dim)), position_bias
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=position_bias.detach().to(q.dtype) if DONG_BANG else position_bias.to(q.dtype), dropout_p=self.dropout if self.training else 0.0, scale=1.0)
    return self.o(y.transpose(1, 2).reshape(B, -1, self.inner_dim)), position_bias


def bat(dong_bang=False):
    """dong_bang keeps the 32-bucket relative position biases at their pretrained values, which allows the memory-efficient kernel."""
    global DONG_BANG
    DONG_BANG = dong_bang
    modeling_t5.T5Attention.forward = forward
    EncoderDecoderCache.reorder_cache = lambda self, beam_idx: self.self_attention_cache.reorder_cache(beam_idx)


def nhom(k):
    """The next batches hold k consecutive decoder sequences per article, which then share one cross-attention cache."""
    global NHOM
    NHOM = k
