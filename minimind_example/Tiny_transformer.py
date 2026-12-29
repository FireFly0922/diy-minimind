"""MiniMind-3 Dense 的 Pre-Norm Decoder Block。"""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """沿最后一维计算 RMS，在 float32 中归一化。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.float()
        inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (self.weight * (values * inverse_rms)).to(x.dtype)


class TransformerBlock(nn.Module):
    """保留 P1 的两个残差分支，额外传递当前层的 KV。"""

    def __init__(self, embed_dim: int, attention: nn.Module, ffn: nn.Module, norm_eps: float):
        super().__init__()
        # 使用官方 Dense 的模块名，使 state_dict 键名逐项对应。
        self.self_attn = attention
        self.mlp = ffn
        self.input_layernorm = RMSNorm(embed_dim, norm_eps)
        self.post_attention_layernorm = RMSNorm(embed_dim, norm_eps)

    def forward(
        self, x: torch.Tensor, rope, start_pos: int, past_key_value=None,
        use_cache: bool = False, attention_mask: torch.Tensor | None = None,
    ):
        attention_output, present = self.self_attn(
            self.input_layernorm(x), rope, start_pos, past_key_value, use_cache, attention_mask,
        )
        x = x + attention_output
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present
