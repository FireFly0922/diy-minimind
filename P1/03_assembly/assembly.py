"""P1 MiniMind-3 Dense 完成版。在本文件定义所有模型模块。"""


import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import MoeCausalLMOutputWithPast


class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"

    def __init__(
        self,
        hidden_size: int = 768,
        num_hidden_layers: int = 8,
        use_moe: bool = False,
        *,
        vocab_size: int = 6400,
        num_attention_heads: int = 8,
        num_key_value_heads: int | None = 4,
        head_dim: int | None = None,
        intermediate_size: int | None = None,
        max_position_embeddings: int = 32768,
        rope_theta: float = 1e6,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
        flash_attn: bool = True,
        hidden_act: str = "silu",
        tie_word_embeddings: bool = True,
        inference_rope_scaling: bool = False,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        **kwargs,
    ):
        super().__init__(
            bos_token_id=bos_token_id, eos_token_id=eos_token_id,
            pad_token_id=pad_token_id, tie_word_embeddings=tie_word_embeddings, **kwargs,
        )
        if use_moe or inference_rope_scaling or hidden_act != "silu":
            raise ValueError("This implementation supports Dense SwiGLU with unscaled RoPE")
        if min(hidden_size, num_hidden_layers, vocab_size, num_attention_heads, max_position_embeddings) <= 0:
            raise ValueError("model dimensions must be positive")
        if head_dim is None and hidden_size % num_attention_heads:
            raise ValueError("hidden size must be divisible by the number of query heads")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = False
        self.vocab_size = vocab_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads if num_key_value_heads is None else num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads if head_dim is None else head_dim
        self.intermediate_size = (
            math.ceil(hidden_size * math.pi / 64) * 64 if intermediate_size is None else intermediate_size
        )
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.dropout = dropout
        self.flash_attn = flash_attn
        self.hidden_act = hidden_act
        self.inference_rope_scaling = False
        self.rope_scaling = None
        if self.num_key_value_heads <= 0 or num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must be divisible by KV heads")
        if self.head_dim <= 0 or self.head_dim % 2 or self.intermediate_size <= 0:
            raise ValueError("head_dim must be positive and even, and intermediate_size must be positive")
        if rms_norm_eps <= 0 or rope_theta <= 0 or not 0 <= dropout < 1:
            raise ValueError("invalid normalization, RoPE or dropout setting")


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


class SwiGLU(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        width, inner = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(width, inner, bias=False)
        self.up_proj = nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.query_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.group_size = self.query_heads // self.kv_heads
        self.dropout = config.dropout
        self.use_sdpa = config.flash_attn
        width = config.hidden_size
        self.q_proj = nn.Linear(width, self.query_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.query_heads * self.head_dim, width, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.resid_dropout = nn.Dropout(self.dropout)

    def split_heads(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        return x.unflatten(-1, (heads, self.head_dim)).transpose(1, 2)

    @staticmethod
    def attention_mask(x, query_length: int, key_length: int, padding_mask):
        # Query 是当前块，Key 含历史块。偏移使带缓存的多 token 续写仍遵守因果约束。
        key_position = torch.arange(key_length, device=x.device)
        query_position = torch.arange(key_length - query_length, key_length, device=x.device)
        allowed = key_position[None, :] <= query_position[:, None]
        if padding_mask is not None:
            allowed = allowed & padding_mask[:, None, None, :].to(torch.bool)
        return allowed

    def forward(self, x, rope, start_pos, past_key_value=None, use_cache=False, attention_mask=None):
        q = self.q_norm(self.split_heads(self.q_proj(x), self.query_heads))
        k = self.k_norm(self.split_heads(self.k_proj(x), self.kv_heads))
        v = self.split_heads(self.v_proj(x), self.kv_heads)
        q, k = rope(q, k, start_pos)

        # 公开的缓存布局是官方的 [B,T,H_kv,D]。扩头只用于 attention 计算。
        key_cache = k.transpose(1, 2)
        value_cache = v.transpose(1, 2)
        if past_key_value is not None:
            key_cache = torch.cat((past_key_value[0], key_cache), dim=1)
            value_cache = torch.cat((past_key_value[1], value_cache), dim=1)
        present = (key_cache, value_cache) if use_cache else None

        k = key_cache.transpose(1, 2)
        v = value_cache.transpose(1, 2)
        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        q_len, k_len = q.size(-2), k.size(-2)
        dropout = self.dropout if self.training else 0.0
        if self.use_sdpa and attention_mask is None and (q_len == k_len or q_len == 1):
            heads = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=q_len == k_len)
        else:
            mask = self.attention_mask(x, q_len, k_len, attention_mask)
            if self.use_sdpa:
                heads = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
            else:
                scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
                # 先用有限值参与 softmax，再清零遮住的项，避免全遮行出现 NaN。
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
                probabilities = scores.softmax(dim=-1).masked_fill(~mask, 0).to(q.dtype)
                heads = F.dropout(probabilities, p=dropout, training=self.training) @ v
        output = heads.transpose(1, 2).reshape(x.size(0), q_len, -1)
        return self.resid_dropout(self.o_proj(output)), present


class TransformerBlock(nn.Module):
    """组装 Pre-RMSNorm 的两条残差支路，并传递当前层 KV。"""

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


def build_block(config: MiniMindConfig) -> TransformerBlock:
    """为当前层创建独立的 attention 和 FFN。"""
    return TransformerBlock(
        config.hidden_size,
        CausalSelfAttention(config),
        SwiGLU(config),
        config.rms_norm_eps,
    )


class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            build_block(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rope = RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty long tensor with shape [B,T]")
        if past_key_values is None:
            past_key_values = [None] * len(self.layers)
        elif len(past_key_values) != len(self.layers):
            raise ValueError("expected one KV cache entry per layer")
        start_pos = 0 if past_key_values[0] is None else past_key_values[0][0].size(1)
        end_pos = start_pos + input_ids.size(1)
        if end_pos > self.rope.max_seq_len:
            raise ValueError("input and past KV exceed max_position_embeddings")
        if attention_mask is not None and attention_mask.shape != (input_ids.size(0), end_pos):
            raise ValueError("attention_mask must include both current and past key positions")
        if any((cache is None and start_pos != 0) or
               (cache is not None and (cache[0].size(1) != start_pos or cache[1].size(1) != start_pos))
               for cache in past_key_values):
            raise ValueError("past KV lengths must agree across layers")

        x = self.dropout(self.embed_tokens(input_ids))
        presents = []
        for layer, past in zip(self.layers, past_key_values):
            x, present = layer(x, self.rope, start_pos, past, use_cache, attention_mask)
            presents.append(present)
        return self.norm(x), tuple(presents) if use_cache else None


class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: MiniMindConfig | None = None):
        super().__init__(config or MiniMindConfig())
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self, input_ids, attention_mask=None, past_key_values=None, use_cache=False,
        logits_to_keep=0, labels=None, **kwargs,
    ):
        if labels is not None:
            if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
                raise ValueError("supervised loss requires logits for every input position")
            if labels.shape != input_ids.shape or labels.dtype != torch.long:
                raise ValueError("labels must be long and have the same shape as input_ids")
            if input_ids.ndim != 2 or input_ids.size(1) < 2:
                raise ValueError("next-token loss needs at least two input positions")

        hidden_states, presents = self.model(
            input_ids, attention_mask, past_key_values, use_cache,
        )
        if isinstance(logits_to_keep, int):
            positions = slice(-logits_to_keep, None)
        else:
            positions = logits_to_keep
        logits = self.lm_head(hidden_states[:, positions, :])

        loss = None
        if labels is not None:
            # 当前位置的 logits 预测下一位置的 token。
            scores = logits[:, :-1, :].reshape(-1, self.config.vocab_size).float()
            expected = labels[:, 1:].reshape(-1)
            loss_sum = F.cross_entropy(scores, expected, ignore_index=-100, reduction="sum")
            supervised_tokens = (expected != -100).sum().clamp_min(1)
            loss = loss_sum / supervised_tokens

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            aux_loss=hidden_states.new_zeros(()),
            past_key_values=presents,
            hidden_states=hidden_states,
        )

    @torch.inference_mode()
    def generate(
        self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85,
        top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True,
        num_return_sequences=1, do_sample=True, repetition_penalty=1.0,
        *, input_ids=None, past_key_values=None, return_kv=False, pad_token_id=None,
    ):
        """返回 prompt 加续写。与固定版 PyTorch rollout 使用相同的调用接口。"""
        tokens = inputs if input_ids is None else input_ids
        if tokens is None or tokens.ndim != 2 or tokens.size(1) == 0:
            raise ValueError("generate requires non-empty input_ids [B,T]")
        if max_new_tokens < 0 or num_return_sequences < 1 or repetition_penalty <= 0:
            raise ValueError("invalid generation length, number of sequences or repetition penalty")
        if do_sample and (not 0 < temperature < math.inf or not 0 < top_p <= 1 or top_k < 0):
            raise ValueError("invalid sampling temperature, top_p or top_k")
        if past_key_values is not None and (num_return_sequences != 1 or not use_cache):
            raise ValueError("reusing an external KV cache requires use_cache and one sequence per input")

        if num_return_sequences > 1:
            tokens = tokens.repeat_interleave(num_return_sequences, dim=0)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat_interleave(num_return_sequences, dim=0)
        if tokens.size(1) > self.config.max_position_embeddings:
            raise ValueError("prompt exceeds max_position_embeddings")
        finished = torch.zeros(tokens.size(0), device=tokens.device, dtype=torch.bool)
        if streamer is not None:
            streamer.put(tokens.cpu())

        available = self.config.max_position_embeddings - tokens.size(1)
        for _ in range(min(max_new_tokens, available)):
            prefix_length = past_key_values[0][0].size(1) if past_key_values else 0
            result = self(
                tokens[:, prefix_length:], attention_mask=attention_mask, past_key_values=past_key_values,
                use_cache=use_cache, logits_to_keep=1,
            )
            scores = result.logits[:, -1].float()
            if repetition_penalty != 1.0:
                seen = scores.gather(1, tokens)
                adjusted = torch.where(seen < 0, seen * repetition_penalty, seen / repetition_penalty)
                scores = scores.scatter(1, tokens, adjusted)
            if do_sample:
                scores = scores / temperature
                if top_k:
                    threshold = scores.topk(min(top_k, scores.size(-1))).values[:, -1:]
                    scores = scores.masked_fill(scores < threshold, -torch.inf)
                if top_p < 1:
                    sorted_scores, order = scores.sort(descending=True)
                    cumulative = sorted_scores.softmax(dim=-1).cumsum(dim=-1)
                    remove = F.pad(cumulative[:, :-1] > top_p, (1, 0), value=False)
                    scores = scores.masked_fill(torch.zeros_like(remove).scatter(1, order, remove), -torch.inf)
                next_id = torch.multinomial(scores.softmax(dim=-1), 1)
            else:
                next_id = scores.argmax(dim=-1, keepdim=True)
            if eos_token_id is not None:
                # 上游 rollout 用 EOS 识别结束，保留其已结束序列的输出约定。
                next_id = torch.where(finished[:, None], eos_token_id, next_id)
                finished |= next_id.squeeze(1) == eos_token_id
            tokens = torch.cat((tokens, next_id), dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat((attention_mask, torch.ones_like(next_id, dtype=attention_mask.dtype)), dim=1)
            past_key_values = result.past_key_values
            if streamer is not None:
                streamer.put(next_id.cpu())
            if eos_token_id is not None and finished.all():
                break
        if streamer is not None:
            streamer.end()
        if return_kv:
            return {"generated_ids": tokens, "past_kv": past_key_values}
        return tokens
