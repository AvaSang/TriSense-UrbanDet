"""Bound FP32 evaluation attention memory without changing parameters/math."""
import types
import torch
from torch.nn import functional as F


def chunked_attention_forward(self, x):
    from mmdet.models.backbones.vit import get_rope
    batch, height, width, channels = x.shape
    x = x.view(batch, -1, channels)
    tokens = height * width
    q = F.linear(x, self.q_proj.weight, self.q_bias)
    k = F.linear(x, self.k_proj.weight, None)
    v = F.linear(x, self.v_proj.weight, self.v_bias)
    q = q.reshape(batch, tokens, self.num_heads, -1).permute(0, 2, 1, 3)
    k = k.reshape(batch, tokens, self.num_heads, -1).permute(0, 2, 1, 3)
    v = v.reshape(batch, tokens, self.num_heads, -1).permute(0, 2, 1, 3)
    if self.rope is not None:
        q = self.rope(q).type_as(v)
        k = self.rope(k).type_as(v)
    else:
        q = get_rope(q, height, width).type_as(v)
        k = get_rope(k, height, width).type_as(v)
    q = q * self.scale
    transposed_k = k.transpose(-2, -1)
    pieces = []
    # Queries are independent; every chunk still attends to all keys. Keep
    # FP32 inference and the same softmax axis instead of reducing precision.
    for start in range(0, tokens, self.query_chunk_size):
        attention = q[:, :, start:start+self.query_chunk_size] @ transposed_k
        attention = attention.softmax(dim=-1).type_as(x)
        pieces.append(attention @ v)
    result = torch.cat(pieces, dim=2).transpose(1, 2).reshape(batch, tokens, -1)
    return self.proj(result).view(batch, height, width, channels)


def enable_chunked_rgb_attention(model, chunk_size=256):
    from mmdet.models.backbones.vit import Attention
    count = 0
    for module in model.backbone.modules():
        if isinstance(module, Attention) and not module.xattn:
            module.query_chunk_size = chunk_size
            module.forward = types.MethodType(chunked_attention_forward, module)
            count += 1
    return count
