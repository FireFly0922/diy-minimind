"""MiniMind-3 Dense 的半维配对 RoPE，Q/K 可有不同头数。"""

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 1e6):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 or max_seq_len <= 0 or base <= 0:
            raise ValueError("RoPE requires an even positive head_dim, length and base")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        frequencies = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), frequencies)
        self.register_buffer("cos_cache", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cache", torch.sin(angles), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0):
        # [B,H,T,D]。位置表 [1,1,T,D/2] 在 batch 和头维上广播。
        end_pos = start_pos + q.size(-2)
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError("positions outside the RoPE table")
        cos = self.cos_cache[None, None, start_pos:end_pos]
        sin = self.sin_cache[None, None, start_pos:end_pos]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            if x.size(-1) != self.head_dim:
                raise ValueError("input head_dim does not match RoPE")
            left, right = x.float().chunk(2, dim=-1)
            # 第 i 维与第 i+D/2 维配对。
            return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(x.dtype)

        return rotate(q), rotate(k)
