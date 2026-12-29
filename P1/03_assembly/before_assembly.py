"""P1 MiniMind-3 Dense 手写练习。先读 assembly_lab.md，再做 TODO A–I。

在本文件独立完成各模型模块，用实现替换对应的 NotImplementedError。
"""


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
        # TODO A：把 BOS/EOS/PAD 和 tie_word_embeddings 交给 PretrainedConfig。
        # 保存模型字段，推导 head_dim、KV 头数和 intermediate_size。
        # 默认 FFN 宽度按 hidden_size * pi 向上取整到 64 的倍数。
        # 检查整数头分组和 RoPE 偶数头宽。练习范围为 Dense、SiLU、普通 RoPE。
        raise NotImplementedError("TODO A: build the Dense configuration")


class RMSNorm(nn.Module):
    """沿最后一维计算 RMS。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # TODO B1：保存 eps，并注册 shape 为 [dim] 的可训练缩放 weight。
        raise NotImplementedError("TODO B1: register the normalization weight")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO B2：以 FP32 计算末维的均方根并缩放。保留广播所需的末维。
        # 返回 shape 和 dtype 与 x 一致的张量。
        raise NotImplementedError("TODO B2: normalize the last dimension")


class RotaryEmbedding(nn.Module):
    """使用前后半维配对，对 Q 和 K 应用旋转位置编码。"""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 1e6):
        super().__init__()
        # TODO C1：根据头宽和 base 构造频率，得到 [max_seq_len,D/2] 的 cos/sin 表。
        # 表应随模型移动设备，且不参与梯度、不写入 checkpoint。
        raise NotImplementedError("TODO C1: register RoPE tables")

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0):
        # TODO C2：用 start_pos 切出当前 T 个绝对位置，在 batch 与头维广播。
        # 第 i 维与第 i+D/2 维配对。Q 和 K 的头数不同，张量各自保留原形状。
        raise NotImplementedError("TODO C2: rotate queries and keys")


class SwiGLU(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # TODO D1：建立 gate_proj、up_proj、down_proj，均无 bias。
        # 前两支 768 → 2432；下投影 2432 → 768。尺寸从 config 取。
        raise NotImplementedError("TODO D1: register SwiGLU projections")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO D2：仅 gate 分支经过 SiLU，再与 up 分支逐元素相乘。
        # 回到 [B,T,768] 才能接 decoder block 的残差。
        raise NotImplementedError("TODO D2: connect SwiGLU branches")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # TODO E1：保存头宽、Q/KV 头数、组大小、dropout 和 SDPA 开关。
        # 注册 q_proj、k_proj、v_proj、o_proj 以及 q_norm、k_norm。
        # Q 投影默认宽 768，K/V 各宽 384；RMSNorm 作用于每个头的 96 维。
        raise NotImplementedError("TODO E1: register GQA projections and norms")

    def split_heads(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        # TODO E2：[B,T,heads*D] → [B,heads,T,D]。
        # 先拆投影末维，再交换 T 与头维；追踪视图、stride 和共享存储。
        raise NotImplementedError("TODO E2: split projection into heads")

    @staticmethod
    def attention_mask(x, query_length: int, key_length: int, padding_mask):
        # TODO E3：返回布尔 mask，True 表示可读。基础大小为 [T_query,T_key]。
        # 在缓存已有 P 个 token 时，第 i 个 query 的绝对位置为 P+i。
        # padding_mask 覆盖全部 key，合并后可广播到 [B,H_q,T_query,T_key]。
        raise NotImplementedError("TODO E3: combine causal and padding masks")

    def forward(self, x, rope, start_pos, past_key_value=None, use_cache=False, attention_mask=None):
        # TODO E4：投影并拆头。先对 Q/K 归一化，再用 start_pos 旋转 Q/K。
        # 缓存保持 [B,T_key,H_kv,D]；历史和新 token 沿时间轴连接。
        # 每个 KV 头只在注意力计算时共享给相邻的 Q 头，缓存仍保留 4 个头。
        # 按掩码做 SDPA 或显式 softmax；eval 时 attention dropout 为 0。
        # 合并头、输出投影，返回 (output, present_or_none)。
        raise NotImplementedError("TODO E4: assemble attention and KV cache")


class TransformerBlock(nn.Module):
    """组装 Pre-RMSNorm 的两条残差支路，并传递当前层 KV。"""

    def __init__(self, embed_dim: int, attention: nn.Module, ffn: nn.Module, norm_eps: float):
        super().__init__()
        # TODO F1：注册 self_attn、mlp、input_layernorm 和 post_attention_layernorm。
        raise NotImplementedError("TODO F1: register the block submodules")

    def forward(
        self, x: torch.Tensor, rope, start_pos: int, past_key_value=None,
        use_cache: bool = False, attention_mask: torch.Tensor | None = None,
    ):
        # TODO F2：分别在 attention 和 FFN 前归一化，每个子层都有残差。
        # FFN 读取第一条残差之后的 x。返回最终残差流和 attention 的 present。
        raise NotImplementedError("TODO F2: connect both residual branches")


def build_block(config: MiniMindConfig) -> TransformerBlock:
    """为当前层创建独立的 attention 和 FFN。"""
    # TODO C：每次都创建新的 CausalSelfAttention 和 SwiGLU，注入 TransformerBlock。
    # 输入/输出残差宽度相同；块负责 Pre-RMSNorm 和残差，注意力负责当前层 KV。
    raise NotImplementedError("TODO F3: assemble one decoder block")


class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # TODO D1：注册 embed_tokens、dropout、layers、norm、rope。
        # 在 ModuleList 中逐层构造 block。RoPE 表在层间共享。
        raise NotImplementedError("TODO G1: register the decoder backbone")

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        # TODO D2：接收 long [B,T]，检查位置上限、层数与缓存长度。
        # 每层读取对应 past；没有历史时从位置 0 开始。mask 长度覆盖全部 key。
        # embedding → 各层 block → final norm。返回 (hidden_states, presents_or_none)。
        raise NotImplementedError("TODO G2: run the decoder backbone")


class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: MiniMindConfig | None = None):
        # TODO H1：初始化框架父类、注册本文件的 MiniMindModel 和无 bias 的 lm_head。
        # 在模块都注册之后通过 post_init 完成初始化与权重绑定。
        raise NotImplementedError("TODO H1: register the backbone and language model head")

    def get_input_embeddings(self):
        # TODO H2：返回实际负责输入查表的模块，供框架访问。
        raise NotImplementedError("TODO H2: expose the input embeddings")

    def get_output_embeddings(self):
        # TODO H3：返回实际负责词表投影的模块。
        raise NotImplementedError("TODO H3: expose the output embeddings")

    def forward(
        self, input_ids, attention_mask=None, past_key_values=None, use_cache=False,
        logits_to_keep=0, labels=None, **kwargs,
    ):
        # TODO H4：从主干取 hidden states 与 caches，通过 lm_head 得到 logits。
        # 生成时保留请求的位置；logits_to_keep=0 表示所有位置。
        # 标签：labels 是同长且未错位的 long [B,T]；只在这里错位一次。
        # 使用 FP32 的 CE 忽略 -100，按有效目标数平均；无标签时 loss 为 None。
        # 返回 MoeCausalLMOutputWithPast，Dense 的 aux_loss 为标量 0。
        raise NotImplementedError("TODO H4: project logits and compute next-token loss")

    @torch.inference_mode()
    def generate(
        self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85,
        top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True,
        num_return_sequences=1, do_sample=True, repetition_penalty=1.0,
        *, input_ids=None, past_key_values=None, return_kv=False, pad_token_id=None,
    ):
        # TODO I（可在接入 rollout 前完成）：根据返回的 cache 确定本轮输入的后缀。
        # 从最后位置的 logits 选择 token，更新 attention_mask，并在 EOS 或预算用完时停止。
        # 先支持贪心；再按接口补上采样、重复惩罚、多序列、streamer 和可选 KV 返回。
        raise NotImplementedError("TODO I: run autoregressive generation")
