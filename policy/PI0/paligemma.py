#!/usr/bin/env python
"""PaliGemma 主干（SigLIP 视觉塔 + Gemma 语言塔 + PaliGemma 多模态拼接）—— 独立实现。

这是 π0 的"backbone"部分，不含任何 π0 特有的东西（动作专家/投影/flow matching 在
`modeling_pi0.py`）。运行时不依赖 transformers / einops。

来源（逐行对齐，仅删减分支）：
  * transformers 5.5.4 `models/gemma/modeling_gemma.py`
    （GemmaAttention / GemmaMLP / GemmaRMSNorm / GemmaRotaryEmbedding / rotate_half）
  * transformers 5.5.4 `models/siglip/modeling_siglip.py`
    （SiglipVisionEmbeddings / SiglipAttention / SiglipMLP / SiglipEncoderLayer）
  * transformers 5.5.4 `models/paligemma/modeling_paligemma.py`
    （PaliGemmaModel.get_image_features / PaliGemmaMultiModalProjector）
  * lerobot 0.6.2 `policies/pi_gemma.py`（PiGemmaRMSNorm / _gated_residual）
    与 `policies/pi0/modeling_pi0.py` 的 `PaliGemmaWithExpertModel` / `compute_layer_complete`
    （VLM 与动作专家共享注意力、block-wise causal mask）

模块命名与官方 ckpt **逐字一致**（`paligemma_with_expert.paligemma.model.vision_tower...`），
因此 `load_state_dict` 可以直接吃 `lerobot/pi0_base` 的张量。

与 transformers 的差异（只删不增）：
  * 不做 attn backend 分派，统一走 eager + 显式 additive mask；
  * 不实现 `DynamicCache`，用本文件的 `KVCache`（prefix prefill 写入，denoise 只读）；
  * 不去实现 `generate()` / 各种 `*Kwargs`，只保留 π0 走到的前向路径；
  * `GemmaModel` 的 `embed_tokens` 允许为 None（动作专家没有词表）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "OPENPI_ATTENTION_MASK_VALUE",
    "GemmaConfig",
    "GemmaForCausalLM",
    "GemmaModel",
    "KVCache",
    "PaliGemmaForConditionalGeneration",
    "PaliGemmaModel",
    "PaliGemmaWithExpertModel",
    "SiglipVisionConfig",
    "make_att_2d_masks",
    "prepare_attention_masks_4d",
]

# openpi 用的掩码常量（比 float32 的 -inf 略小一点，避免 NaN）
OPENPI_ATTENTION_MASK_VALUE = -2.3819763e38


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class GemmaConfig:
    """Gemma 变体参数（对应 openpi `gemma.py: Config`）。

    `width` 是 hidden size；注意 `num_heads * head_dim` 可以大于 width
    （gemma_300m: 8*256=2048 > 1024，因此 q/o 投影不是方阵）。
    """

    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int = 257152
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0


def get_gemma_config(variant: str) -> GemmaConfig:
    """与 lerobot `get_gemma_config` 相同的两个变体。"""
    if variant == "gemma_300m":
        return GemmaConfig(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
    if variant == "gemma_2b":
        return GemmaConfig(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
    raise ValueError(f"Unknown gemma variant: {variant}")


@dataclass
class SiglipVisionConfig:
    """SigLIP 视觉塔参数（PaliGemma 用的那一套，`vision_use_head=False`）。"""

    hidden_size: int = 1152
    intermediate_size: int = 4304  # lerobot 显式改成 4304（transformers 默认 4096）
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 14
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu_pytorch_tanh"
    projection_dim: int = 2048  # 多模态投影的输出维度（真实配置下等于文本 hidden）

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


# ---------------------------------------------------------------------------
# 通用算子
# ---------------------------------------------------------------------------
def rotate_half(x: Tensor) -> Tensor:
    """RoPE 的旋转：前一半取负后一半、后一半取前一半。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int = 1) -> tuple[Tensor, Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: Tensor, n_rep: int) -> Tensor:
    """GQA：把 (B, kv_heads, T, D) 复制成 (B, heads, T, D)。"""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float,
    num_key_value_groups: int,
) -> Tensor:
    """标准 softmax 注意力；mask 是 additive 的 (B, 1, T, S)。"""
    key_states = repeat_kv(key, num_key_value_groups)
    value_states = repeat_kv(value, num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous()


def make_att_2d_masks(pad_masks: Tensor, att_masks: Tensor) -> Tensor:
    """openpi/big_vision 的 block-wise causal mask（逐字搬运）。

    `att_masks` 为 1 的位置表示"新块开始"，同一个块内双向可见；
    `pad_masks` 为 False 的位置不可见。
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def prepare_attention_masks_4d(att_2d_masks: Tensor, dtype: torch.dtype | None = None) -> Tensor:
    """bool (B, T, S) -> additive float (B, 1, T, S)。"""
    result = torch.where(att_2d_masks[:, None, :, :], 0.0, OPENPI_ATTENTION_MASK_VALUE)
    return result.to(dtype=dtype) if dtype is not None else result


class KVCache:
    """每层一对 (k, v)，只用于 prefix prefill -> denoise 的只读复用。

    形状：(B, num_kv_heads, seq, head_dim)，与 transformers `DynamicCache` 的语义等价。
    """

    def __init__(self, entries: list[tuple[Tensor, Tensor]] | None = None):
        self.entries: list[tuple[Tensor, Tensor]] = entries or []

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        return self.entries[idx]

    def append(self, k: Tensor, v: Tensor) -> None:
        self.entries.append((k, v))

    def clone(self) -> KVCache:
        return KVCache([(k.clone(), v.clone()) for k, v in self.entries])

    @property
    def seq_length(self) -> int:
        return self.entries[0][0].shape[2] if self.entries else 0


# ---------------------------------------------------------------------------
# Gemma
# ---------------------------------------------------------------------------
class GemmaRMSNorm(nn.Module):
    """Gemma 的 RMSNorm：weight 以 0 初始化，前向用 (1 + weight)。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


class PiGemmaRMSNorm(nn.Module):
    """PiGemma 版 RMSNorm（支持 AdaRMS）。π0 不用 AdaRMS，`cond=None` 时等价于 GemmaRMSNorm。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)
        normed = normed * (1.0 + self.weight.float())
        return normed.to(dtype)


class GemmaMLP(nn.Module):
    def __init__(self, config: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.width, config.mlp_dim, bias=False)
        self.up_proj = nn.Linear(config.width, config.mlp_dim, bias=False)
        self.down_proj = nn.Linear(config.mlp_dim, config.width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class GemmaRotaryEmbedding(nn.Module):
    """Gemma 的 RoPE（theta=10000，无 scaling）。`inv_freq` 不是持久 buffer。"""

    def __init__(self, config: GemmaConfig):
        super().__init__()
        dim = config.head_dim
        self.attention_scaling = 1.0
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class GemmaAttention(nn.Module):
    def __init__(self, config: GemmaConfig):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.num_heads = config.num_heads
        self.num_key_value_heads = config.num_kv_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(config.width, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.width, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.width, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.width, bias=False)

    def project_qkv(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        return query, key, value

    def attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        input_shape: torch.Size,
    ) -> Tensor:
        attn_output = eager_attention_forward(
            query, key, value, attention_mask, self.scaling, self.num_key_value_groups
        )
        return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous())


class GemmaDecoderLayer(nn.Module):
    def __init__(self, config: GemmaConfig):
        super().__init__()
        self.self_attn = GemmaAttention(config)
        self.mlp = GemmaMLP(config)
        self.input_layernorm = PiGemmaRMSNorm(config.width, eps=config.rms_norm_eps)
        self.post_attention_layernorm = PiGemmaRMSNorm(config.width, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        cos: Tensor,
        sin: Tensor,
        cache: KVCache | None = None,
        cache_index: int | None = None,
    ) -> Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        input_shape = hidden_states.shape[:-1]
        query, key, value = self.self_attn.project_qkv(hidden_states)
        query, key = apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)

        if cache is not None and cache_index is not None:
            if cache_index < len(cache):
                past_key, past_value = cache[cache_index]
                key = torch.cat([past_key, key], dim=2)
                value = torch.cat([past_value, value], dim=2)
            else:
                cache.append(key, value)

        hidden_states = self.self_attn.attend(query, key, value, attention_mask, input_shape)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class GemmaScaledWordEmbedding(nn.Embedding):
    """Gemma 的词嵌入会乘上 sqrt(hidden_size)（transformers 里是 `GemmaScaledWordEmbedding`）。"""

    def __init__(self, num_embeddings: int, embedding_dim: int, embed_scale: float):
        super().__init__(num_embeddings, embedding_dim)
        self.embed_scale = embed_scale

    def forward(self, input_ids: Tensor) -> Tensor:
        return super().forward(input_ids) * self.embed_scale


class GemmaModel(nn.Module):
    """Gemma 解码器栈（可作 VLM 的语言塔，也可作 π0 的动作专家）。"""

    def __init__(self, config: GemmaConfig, *, with_embed_tokens: bool = True):
        super().__init__()
        self.config = config
        self.embed_tokens = (
            GemmaScaledWordEmbedding(config.vocab_size, config.width, embed_scale=config.width**0.5)
            if with_embed_tokens
            else None
        )
        self.layers = nn.ModuleList([GemmaDecoderLayer(config) for _ in range(config.depth)])
        self.norm = PiGemmaRMSNorm(config.width, eps=config.rms_norm_eps)
        self.rotary_emb = GemmaRotaryEmbedding(config)

    def forward(
        self,
        inputs_embeds: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> Tensor:
        hidden_states = inputs_embeds
        if self.layers and self.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            hidden_states = hidden_states.to(torch.bfloat16)

        cos, sin = self.rotary_emb(hidden_states, position_ids)
        for i, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cos=cos,
                sin=sin,
                cache=cache if use_cache else None,
                cache_index=i,
            )
        return self.norm(hidden_states)


class GemmaForCausalLM(nn.Module):
    """只为键名兼容而保留（ckpt 里有 `*.lm_head.weight`）。"""

    def __init__(self, config: GemmaConfig, *, with_embed_tokens: bool = True):
        super().__init__()
        self.model = GemmaModel(config, with_embed_tokens=with_embed_tokens)
        self.lm_head = nn.Linear(config.width, config.vocab_size, bias=False)


# ---------------------------------------------------------------------------
# SigLIP 视觉塔
# ---------------------------------------------------------------------------
class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.num_patches = config.num_patches
        self.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.position_embedding = nn.Embedding(self.num_patches, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(self.num_patches).expand((1, -1)), persistent=False)

    def forward(self, pixel_values: Tensor) -> Tensor:
        patch_embeds = self.patch_embedding(pixel_values)  # (B, C, H', W')
        embeddings = patch_embeds.flatten(2).transpose(1, 2)  # (B, num_patches, D)
        return embeddings + self.position_embedding(self.position_ids)


class SiglipAttention(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        queries = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        keys = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        values = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        attn_weights = torch.matmul(queries, keys.transpose(2, 3)) * self.scale
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(queries.dtype)
        attn_output = torch.matmul(attn_weights, values)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
        return self.out_proj(attn_output)


class SiglipMLP(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states), approximate="tanh"))


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = SiglipAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(self, hidden_states: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(self.layer_norm1(hidden_states), attention_mask)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.layer_norm2(hidden_states))
        return residual + hidden_states


class SiglipEncoder(nn.Module):
    """`encoder.layers.*` 这层容器不能省：官方 ckpt 的键名就是 `...encoder.layers.N...`。"""

    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.layers = nn.ModuleList([SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, hidden_states: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=attention_mask)
        return hidden_states


class SiglipVisionTransformer(nn.Module):
    """没有 pooling head（PaliGemma 的 `vision_use_head=False`）。"""

    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        hidden_states = self.embeddings(pixel_values)
        hidden_states = self.encoder(hidden_states, attention_mask=attention_mask)
        return self.post_layernorm(hidden_states)


class SiglipVisionModel(nn.Module):
    """`vision_tower`：把 (B, 3, 224, 224) 变成 (B, 256, 1152)。"""

    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return self.vision_model(pixel_values, attention_mask=attention_mask)


class PaliGemmaMultiModalProjector(nn.Module):
    """1152 -> 2048 的线性投影（带 bias）。输出维取 vision_config.projection_dim。"""

    def __init__(self, vision_hidden: int, projection_dim: int):
        super().__init__()
        self.linear = nn.Linear(vision_hidden, projection_dim)

    def forward(self, image_features: Tensor) -> Tensor:
        return self.linear(image_features)


# ---------------------------------------------------------------------------
# PaliGemma（VLM）
# ---------------------------------------------------------------------------
class PaliGemmaModel(nn.Module):
    def __init__(self, text_config: GemmaConfig, vision_config: SiglipVisionConfig):
        super().__init__()
        self.vision_tower = SiglipVisionModel(vision_config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(
            vision_config.hidden_size, vision_config.projection_dim
        )
        self.language_model = GemmaModel(text_config, with_embed_tokens=True)

    def get_image_features(self, pixel_values: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """视觉塔 -> post_layernorm -> 多模态投影（PaliGemma 的 pooler_output）。"""
        last_hidden_state = self.vision_tower(pixel_values, attention_mask=attention_mask)
        return self.multi_modal_projector(last_hidden_state)


class PaliGemmaForConditionalGeneration(nn.Module):
    """持有 `model` 与 `lm_head`；`lm_head.weight` 与词嵌入共享（ckpt 只存一份）。"""

    def __init__(self, text_config: GemmaConfig, vision_config: SiglipVisionConfig):
        super().__init__()
        self.model = PaliGemmaModel(text_config, vision_config)
        self.lm_head = nn.Linear(text_config.width, text_config.vocab_size, bias=False)
        # tie_word_embeddings=True：官方 ckpt 里没有 embed_tokens.weight，只有 lm_head.weight
        self.model.language_model.embed_tokens.weight = self.lm_head.weight

    @property
    def language_model(self) -> GemmaModel:
        return self.model.language_model


# ---------------------------------------------------------------------------
# VLM + 动作专家（共享注意力）
# ---------------------------------------------------------------------------
class PaliGemmaWithExpertModel(nn.Module):
    """π0 的核心骨架：PaliGemma（VLM）与 Gemma action expert 逐层共享一次注意力。

    前向有三种调用方式（与 lerobot/openpi 一致）：
      1. `inputs_embeds=[prefix, None]` + `use_cache=True`：只跑 VLM，写出 prefix 的 K/V；
      2. `inputs_embeds=[None, suffix]` + `past_key_values=...`：只跑专家，读 prefix 的 K/V；
      3. `inputs_embeds=[prefix, suffix]`：两边一起跑（训练时的完整前向）。
    """

    def __init__(
        self,
        vlm_config: GemmaConfig,
        action_expert_config: GemmaConfig,
        vision_config: SiglipVisionConfig | None = None,
        *,
        precision: torch.dtype = torch.float32,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
    ):
        super().__init__()
        vision_config = vision_config or SiglipVisionConfig()
        self.precision = precision
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only

        self.paligemma = PaliGemmaForConditionalGeneration(vlm_config, vision_config)
        self.gemma_expert = GemmaForCausalLM(action_expert_config, with_embed_tokens=False)
        self.gemma_expert.model.embed_tokens = None

        self.to_bfloat16_for_selected_params(precision)
        self._set_requires_grad()

    # ------------------------------------------------------------------ 精度
    def to_bfloat16_for_selected_params(self, precision: torch.dtype = torch.bfloat16) -> None:
        if precision == torch.bfloat16:
            self.to(dtype=torch.bfloat16)
        elif precision == torch.float32:
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        # 视觉路径与所有 norm 保持 float32（与 openpi/lerobot 的选择一致）
        keep_fp32 = ("vision_tower", "multi_modal_projector", "input_layernorm", "post_attention_layernorm", "norm")
        for name, param in self.named_parameters():
            if any(sel in name for sel in keep_fp32):
                param.data = param.data.to(dtype=torch.float32)

    def _set_requires_grad(self) -> None:
        if self.freeze_vision_encoder:
            self.paligemma.model.vision_tower.eval()
            for param in self.paligemma.model.vision_tower.parameters():
                param.requires_grad = False
        if self.train_expert_only:
            self.paligemma.eval()
            for param in self.paligemma.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision_encoder:
            self.paligemma.model.vision_tower.eval()
        if self.train_expert_only:
            self.paligemma.eval()
        return self

    # ------------------------------------------------------------------ 嵌入
    def embed_image(self, image: Tensor) -> Tensor:
        """(B, 3, H, W) float32 -> (B, 256, text_width)。"""
        out_dtype = image.dtype
        if image.dtype != torch.float32:
            image = image.to(torch.float32)
        features = self.paligemma.model.get_image_features(image)
        return features.to(out_dtype) if features.dtype != out_dtype else features

    def embed_language_tokens(self, tokens: Tensor) -> Tensor:
        return self.paligemma.model.language_model.embed_tokens(tokens)

    # ------------------------------------------------------------------ 前向
    def forward(
        self,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: KVCache | None = None,
        inputs_embeds: list[Tensor | None] | None = None,
        use_cache: bool | None = None,
    ) -> tuple[list[Tensor | None], KVCache | None]:
        if inputs_embeds is None:
            raise ValueError("inputs_embeds must be a [prefix, suffix] pair (either entry may be None)")
        prefix, suffix = inputs_embeds

        if suffix is None:
            out, cache = self._forward_prefix(prefix, attention_mask, position_ids, use_cache)
            return [out, None], cache
        if prefix is None:
            out = self._forward_suffix(suffix, attention_mask, position_ids, past_key_values)
            return [None, out], None
        prefix_out, suffix_out = self._forward_joint(prefix, suffix, attention_mask, position_ids)
        return [prefix_out, suffix_out], None

    def _forward_prefix(
        self,
        prefix: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        use_cache: bool | None,
    ) -> tuple[Tensor, KVCache | None]:
        cache = KVCache() if use_cache else None
        out = self.paligemma.model.language_model.forward(
            inputs_embeds=prefix,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=bool(use_cache),
        )
        return out, cache

    def _forward_suffix(
        self,
        suffix: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        past_key_values: KVCache | None,
    ) -> Tensor:
        """专家层读 prefix 的 K/V：每层把 (cached_k, suffix_k) 拼起来做一次注意力。"""
        expert = self.gemma_expert.model
        hidden_states = suffix
        if expert.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            hidden_states = hidden_states.to(torch.bfloat16)
        cos, sin = expert.rotary_emb(hidden_states, position_ids)

        for i, layer in enumerate(expert.layers):
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            input_shape = normed.shape[:-1]
            query, key, value = layer.self_attn.project_qkv(normed)
            query, key = apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)

            if past_key_values is not None and i < len(past_key_values):
                prefix_key, prefix_value = past_key_values[i]
                key = torch.cat([prefix_key, key], dim=2)
                value = torch.cat([prefix_value, value], dim=2)

            hidden_states = layer.self_attn.attend(query, key, value, attention_mask, input_shape)
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states

        return expert.norm(hidden_states)

    def _forward_joint(
        self,
        prefix: Tensor,
        suffix: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """逐层联合注意力（等价 lerobot `compute_layer_complete`）。"""
        vlm_layers = self.paligemma.model.language_model.layers
        expert_layers = self.gemma_expert.model.layers
        rotary_emb = self.paligemma.model.language_model.rotary_emb

        hidden_states = [prefix, suffix]
        # RoPE 只需要 position_ids，dtype 跟随当前的 q 权重
        probe = torch.zeros(
            hidden_states[0].shape[0],
            hidden_states[0].shape[1],
            vlm_layers[0].self_attn.head_dim,
            device=hidden_states[0].device,
            dtype=vlm_layers[0].self_attn.q_proj.weight.dtype,
        )
        cos, sin = rotary_emb(probe, position_ids)

        for vlm_layer, expert_layer in zip(vlm_layers, expert_layers, strict=True):
            layers = (vlm_layer, expert_layer)
            queries, keys, values, residuals = [], [], [], []
            for i, hs in enumerate(hidden_states):
                layer = layers[i]
                normed = layer.input_layernorm(hs)
                query, key, value = layer.self_attn.project_qkv(normed)
                queries.append(query)
                keys.append(key)
                values.append(value)
                residuals.append(hs)

            query = torch.cat(queries, dim=2)
            key = torch.cat(keys, dim=2)
            value = torch.cat(values, dim=2)
            query, key = apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)

            batch_size = query.shape[0]
            vlm_attn = vlm_layer.self_attn
            attn_output = eager_attention_forward(
                query, key, value, attention_mask, vlm_attn.scaling, vlm_attn.num_key_value_groups
            )
            head_dim = vlm_attn.head_dim
            attn_output = attn_output.reshape(batch_size, -1, vlm_attn.num_heads * head_dim)

            outputs = []
            start = 0
            for i, hs in enumerate(residuals):
                layer = layers[i]
                end = start + hs.shape[1]
                out_emb = layer.self_attn.o_proj(attn_output[:, start:end])
                out_emb = hs + out_emb
                after_first_residual = out_emb
                out_emb = layer.post_attention_layernorm(out_emb)
                if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                    out_emb = out_emb.to(dtype=torch.bfloat16)
                out_emb = layer.mlp(out_emb)
                outputs.append(after_first_residual + out_emb)
                start = end
            hidden_states = outputs

        prefix_out = self.paligemma.model.language_model.norm(hidden_states[0])
        suffix_out = self.gemma_expert.model.norm(hidden_states[1])
        return prefix_out, suffix_out
