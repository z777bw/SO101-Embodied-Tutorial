#!/usr/bin/env python
"""π0（pi-zero）—— flow-matching VLA 的 π0 部分（不含 PaliGemma 主干）。

主干（SigLIP 视觉塔 + Gemma 语言塔 + 双塔共享注意力）在 `paligemma.py`；
本文件只有 π0 新增的东西：

    state_proj / action_in_proj / action_out_proj / action_time_mlp_{in,out}
    embed_prefix（图像 + 语言 token，att_masks 全 0：整块双向）
    embed_suffix（state + 时间步 + 带噪动作，att_masks=[1,0,0,...]：状态+动作块内双向）
    forward（训练：x_t = t·noise + (1-t)·action，回归 u_t = noise - action）
    sample_actions（推理：prefix 只算一次 K/V，再 10 步 Euler 积分）

来源：lerobot 0.6.2 `policies/pi0/modeling_pi0.py`（PI0Pytorch）与
openpi `models_pi0.py` / `pi0_pytorch.py`（Apache-2.0），算子顺序与 mask 语义逐行对齐。
运行时不依赖 transformers / lerobot。
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .paligemma import (
    GemmaConfig,
    PaliGemmaWithExpertModel,
    SiglipVisionConfig,
    get_gemma_config,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)

OBS_STATE = "observation.state"
ACTION = "action"
OBS_IMAGES = "observation.images"
OBS_LANGUAGE_TOKENS = "observation.language.tokens"
OBS_LANGUAGE_ATTENTION_MASK = "observation.language.attention_mask"

DEFAULT_IMAGE_SIZE = 224

__all__ = [
    "ACTION",
    "PI0",
    "PI0Config",
    "PI0Policy",
    "create_sinusoidal_pos_embedding",
    "load_pi0",
    "load_pi0_weights",
    "pad_vector",
    "sample_noise",
    "sample_time_beta",
]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class PI0Config:
    """与 lerobot `PI0Config` 同名字段（默认值 = `lerobot/pi0_base` 的配置）。"""

    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32

    # flow matching
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    image_resolution: tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    empty_cameras: int = 0

    # 训练/微调开关（不影响结构）
    gradient_checkpointing: bool = False
    freeze_vision_encoder: bool = False
    train_expert_only: bool = False
    tokenizer_max_length: int = 48

    # 元信息
    device: str = "cpu"
    preset: str | None = None
    fps: float | None = None
    input_features: dict[str, Any] = field(default_factory=dict)
    output_features: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.image_resolution = tuple(self.image_resolution)
        if self.image_resolution[0] != self.image_resolution[1]:
            raise ValueError(f"PaliGemma expects square images, got {self.image_resolution}")

    # --- 特征查询（与 lerobot 的命名保持一致） ---
    @property
    def image_features(self) -> dict[str, Any]:
        return {k: v for k, v in (self.input_features or {}).items() if _ftype(v) == "VISUAL"}

    @property
    def robot_state_feature(self):
        for name, ft in (self.input_features or {}).items():
            if _ftype(ft) == "STATE" and name == OBS_STATE:
                return ft
        return None

    @property
    def action_feature(self):
        for name, ft in (self.output_features or {}).items():
            if _ftype(ft) == "ACTION" and name == ACTION:
                return ft
        return None

    @property
    def action_dim(self) -> int:
        if self.action_feature is None:
            return self.max_action_dim
        return int(self.action_feature["shape"][0] if isinstance(self.action_feature, dict) else self.action_feature.shape[0])

    # --- 序列化 ---
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PI0Config:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_yaml(cls, path: str | Path) -> PI0Config:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "policy" in data:
            fields = dict(data["policy"] or {})
            meta = {k: v for k, v in data.items() if k != "policy"}
        else:
            fields, meta = dict(data), {}
        known = set(cls.__dataclass_fields__)
        unknown = set(fields) - known
        if unknown:
            raise ValueError(f"unknown PI0 config field(s) in {path}: {sorted(unknown)}")
        fields.setdefault("preset", meta.get("name"))
        fields.setdefault("fps", meta.get("fps"))
        return cls(**fields)

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.__dataclass_fields__}
        out["type"] = "pi0"
        return out


def _ftype(feature) -> str:
    if feature is None:
        return ""
    if isinstance(feature, dict):
        return str(feature.get("type", ""))
    return str(getattr(feature, "type", ""))


def _shape_of(feature) -> tuple[int, ...]:
    if isinstance(feature, dict):
        return tuple(feature["shape"])
    return tuple(feature.shape)


# ---------------------------------------------------------------------------
# flow matching / 位置编码
# ---------------------------------------------------------------------------
def pad_vector(vector: Tensor, new_dim: int) -> Tensor:
    """把最后一维零填充到 new_dim（已经是 new_dim 或更长则原样返回，openpi 约定）。"""
    if vector.shape[-1] == new_dim:
        return vector
    if vector.shape[-1] > new_dim:
        return vector
    return F.pad(vector, (0, new_dim - vector.shape[-1]))


def create_sinusoidal_pos_embedding(
    time: Tensor, dimension: int, min_period: float, max_period: float
) -> Tensor:
    """时间步的正弦编码；周期在 [min_period, max_period] 之间按 log 均匀分布。"""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim not in (1, 2):
        raise ValueError("time must have shape (batch_size,) or (batch_size, action_horizon)")

    # 与 lerobot `get_safe_dtype(torch.float64, ...)` 一致：只有 mps/xpu 才退化成 float32
    dtype = torch.float32 if time.device.type in ("mps", "xpu") else torch.float64
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=time.device)
    period = min_period * (max_period / min_period) ** fraction

    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = time[..., None] * scaling_factor
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)


def sample_beta(alpha: float, beta: float, bsize: int, device) -> Tensor:
    """Beta 分布采样（openpi 逐字）；MPS 不支持时退回 CPU 再搬回去。"""
    alpha_t = torch.tensor(alpha, dtype=torch.float32)
    beta_t = torch.tensor(beta, dtype=torch.float32)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,)).to(device)


def sample_noise(shape, device) -> Tensor:
    return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)


def sample_time_beta(bsize: int, device, *, alpha: float, beta: float, scale: float, offset: float) -> Tensor:
    return (sample_beta(alpha, beta, bsize, device) * scale + offset).to(dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# π0 网络本体
# ---------------------------------------------------------------------------
class PI0(nn.Module):
    """π0 的完整网络：PaliGemma + 动作专家 + π0 的投影与 flow-matching 逻辑。"""

    def __init__(
        self,
        config: PI0Config,
        *,
        vlm_config: GemmaConfig | None = None,
        expert_config: GemmaConfig | None = None,
        vision_config: SiglipVisionConfig | None = None,
    ):
        super().__init__()
        self.config = config

        # 默认按 variant 查表（gemma_2b / gemma_300m）；显式传三份 config 可以搭小模型做对拍
        vlm_config = vlm_config or get_gemma_config(config.paligemma_variant)
        expert_config = expert_config or get_gemma_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            vlm_config,
            expert_config,
            vision_config or SiglipVisionConfig(image_size=config.image_resolution[0]),
            precision=_resolve_dtype(config.dtype),
            freeze_vision_encoder=config.freeze_vision_encoder,
            train_expert_only=config.train_expert_only,
        )

        self.action_in_proj = nn.Linear(config.max_action_dim, expert_config.width)
        self.action_out_proj = nn.Linear(expert_config.width, config.max_action_dim)
        self.state_proj = nn.Linear(config.max_state_dim, expert_config.width)
        self.action_time_mlp_in = nn.Linear(2 * expert_config.width, expert_config.width)
        self.action_time_mlp_out = nn.Linear(expert_config.width, expert_config.width)

    # ---------------- 采样 ----------------
    def sample_noise(self, shape, device) -> Tensor:
        return sample_noise(shape, device)

    def sample_time(self, bsize, device) -> Tensor:
        return sample_time_beta(
            bsize,
            device,
            alpha=self.config.time_sampling_beta_alpha,
            beta=self.config.time_sampling_beta_beta,
            scale=self.config.time_sampling_scale,
            offset=self.config.time_sampling_offset,
        )

    # ---------------- 前缀：图像 + 语言 ----------------
    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks) -> tuple[Tensor, Tensor, Tensor]:
        embs, pad_masks, att_masks = [], [], []

        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = self.paligemma_with_expert.embed_image(img)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        bsize = pad_masks.shape[0]
        return embs, pad_masks, att_masks[None, :].expand(bsize, len(att_masks))

    # ---------------- 后缀：state + 时间 + 带噪动作 ----------------
    def embed_suffix(self, state, noisy_actions, timestep):
        embs, pad_masks, att_masks = [], [], []

        if self.state_proj.weight.dtype == torch.float32:
            state = state.to(torch.float32)

        state_emb = self.state_proj(state)
        embs.append(state_emb[:, None, :])
        bsize = state_emb.shape[0]
        device = state_emb.device

        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        att_masks += [1]

        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=self.config.min_period,
            max_period=self.config.max_period,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        action_emb = self.action_in_proj(noisy_actions)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        x = self.action_time_mlp_in(action_time_emb)
        x = F.silu(x)
        action_time_emb = self.action_time_mlp_out(x)

        embs.append(action_time_emb)
        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # 图像/语言/state 不参与动作块的注意力（动作块内双向）
        att_masks += [1] + ([0] * (self.config.chunk_size - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        return embs, pad_masks, att_masks[None, :].expand(bsize, len(att_masks))

    # ---------------- 训练前向 ----------------
    def forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise, time) -> Tensor:
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, time)

        if (
            self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        outputs, _ = self.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(att_2d_masks),
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )
        suffix_out = outputs[1][:, -self.config.chunk_size :].to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return F.mse_loss(u_t, v_t, reduction="none")

    # ---------------- 推理 ----------------
    @torch.no_grad()
    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, num_steps=None):
        if num_steps is None:
            num_steps = self.config.num_inference_steps
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(prefix_att_2d_masks),
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / num_steps
        x_t = noise
        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)
            v_t = self.denoise_step(
                state=state,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=time_tensor,
            )
            x_t = x_t + dt * v_t

        return x_t

    def denoise_step(self, state, prefix_pad_masks, past_key_values, x_t, timestep):
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs, _ = self.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(full_att_2d_masks),
            position_ids=position_ids,
            past_key_values=past_key_values.clone(),
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
        )
        suffix_out = outputs[1][:, -self.config.chunk_size :].to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)


def _resolve_dtype(name: str | torch.dtype | None) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    if name in (None, "float32"):
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    raise ValueError(f"unsupported dtype {name!r}")


# ---------------------------------------------------------------------------
# 策略外壳（batch 接口）
# ---------------------------------------------------------------------------
class PI0Policy(nn.Module):
    """在 `PI0` 外面加：图像预处理、state/action padding、动作队列。

    batch 约定（与 lerobot 相同）：
        observation.images.<cam>       (B, 3, H, W) float32 [0,1]
        observation.state              (B, state_dim)
        observation.language.tokens    (B, L) int64
        observation.language.attention_mask (B, L) bool
        action                         (B, chunk_size, action_dim)   # 训练时需要
    """

    def __init__(
        self,
        config: PI0Config,
        *,
        vlm_config: GemmaConfig | None = None,
        expert_config: GemmaConfig | None = None,
        vision_config: SiglipVisionConfig | None = None,
    ):
        super().__init__()
        self.config = config
        self.model = PI0(
            config, vlm_config=vlm_config, expert_config=expert_config, vision_config=vision_config
        )
        self.reset()

    def reset(self):
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)

    # --- 图像：[0,1] (B,C,H,W) -> [-1,1] (B,C,224,224) ---
    def _preprocess_images(self, batch: dict[str, Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        device = next(self.parameters()).device
        present = [k for k in self.config.image_features if k in batch]
        missing = [k for k in self.config.image_features if k not in batch]
        if len(present) == 0 and len(missing) == 0:
            raise ValueError("no image features configured nor present in the batch")

        images, img_masks = [], []
        for key in present:
            img = batch[key]
            if img.device != device:
                img = img.to(device)
            if img.dtype != torch.float32:
                img = img.to(torch.float32)
            channels_first = img.shape[1] == 3
            if channels_first:
                img = img.permute(0, 2, 3, 1)  # B,C,H,W -> B,H,W,C
            if tuple(img.shape[1:3]) != self.config.image_resolution:
                img = resize_with_pad(img, *self.config.image_resolution)
            img = img * 2.0 - 1.0  # SigLIP 期望 [-1, 1]
            if channels_first:
                img = img.permute(0, 3, 1, 2)
            images.append(img)
            img_masks.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))

        # 缺失的相机用全 -1 图像 + 全 0 mask 占位
        for _ in range(len(missing) + self.config.empty_cameras):
            img = torch.full_like(images[0], -1.0)
            images.append(img)
            img_masks.append(torch.zeros(images[0].shape[0], dtype=torch.bool, device=device))
        return images, img_masks

    def prepare_state(self, batch: dict[str, Tensor]) -> Tensor:
        state = batch[OBS_STATE]
        if state.ndim == 3:  # (B, 1, D) -> (B, D)
            state = state[:, 0]
        return pad_vector(state, self.config.max_state_dim)

    def prepare_action(self, batch: dict[str, Tensor]) -> Tensor:
        return pad_vector(batch[ACTION], self.config.max_action_dim)

    def _inputs(self, batch: dict[str, Tensor]):
        images, img_masks = self._preprocess_images(batch)
        return (
            images,
            img_masks,
            batch[OBS_LANGUAGE_TOKENS],
            batch[OBS_LANGUAGE_ATTENTION_MASK],
        )

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        images, img_masks, lang_tokens, lang_masks = self._inputs(batch)
        state = self.prepare_state(batch)
        actions = self.model.sample_actions(images, img_masks, lang_tokens, lang_masks, state)
        return actions[:, :, : self.config.action_dim]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        images, img_masks, lang_tokens, lang_masks = self._inputs(batch)
        state = self.prepare_state(batch)
        actions = self.prepare_action(batch)
        noise = self.model.sample_noise(actions.shape, actions.device)
        time = self.model.sample_time(actions.shape[0], actions.device)
        losses = self.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        losses = losses[:, :, : self.config.action_dim]
        loss = losses.mean()
        return loss, {"loss": loss.item(), "loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().tolist()}

    def get_optim_params(self):
        return self.parameters()


def resize_with_pad(images: Tensor, height: int, width: int, mode: str = "bilinear") -> Tensor:
    """保持长宽比 resize 到 (height, width)，剩余部分居中补 0（openpi 逐字）。

    输入输出都是 (B, H, W, C)；float32 输入会被 clamp 到 [0, 1]。
    """
    images = images.permute(0, 3, 1, 2)
    _, _, cur_height, cur_width = images.shape
    ratio = max(cur_width / width, cur_height / height)
    resized_height, resized_width = int(cur_height / ratio), int(cur_width / ratio)
    resized = F.interpolate(
        images, size=(resized_height, resized_width), mode=mode, align_corners=False if mode == "bilinear" else None
    )
    if images.dtype == torch.uint8:
        resized = torch.round(resized).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized = resized.clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    pad_h0, rem_h = divmod(height - resized_height, 2)
    pad_w0, rem_w = divmod(width - resized_width, 2)
    padded = F.pad(
        resized,
        (pad_w0, pad_w0 + rem_w, pad_h0, pad_h0 + rem_h),
        mode="constant",
        value=0 if images.dtype == torch.uint8 else 0.0,
    )
    return padded.permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# 权重加载
# ---------------------------------------------------------------------------
def _read_safetensors(path: Path, only_keys: list[str] | None = None) -> dict[str, Tensor]:
    from safetensors import safe_open

    shards = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not shards:
        raise FileNotFoundError(f"no *.safetensors in {path}")
    state_dict: dict[str, Tensor] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for key in f:
                if only_keys is not None and not any(re.match(p, key) for p in only_keys):
                    continue
                state_dict[key] = f.get_tensor(key)
    return state_dict


def load_pi0_weights(
    model: nn.Module,
    path_or_dir: str | Path,
    *,
    only_keys: list[str] | None = None,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """把 HF/safetensors 权重灌进模型，返回 (missing, unexpected)。

    处理两件官方 ckpt 特有的东西：
      * `language_model.embed_tokens.weight` 与 `lm_head.weight` 共享，ckpt 里只存后者；
      * `only_keys`：只加载匹配的 tensor（显存/内存不够时可以按层抽查）。
    """
    state_dict = _read_safetensors(Path(path_or_dir), only_keys=only_keys)

    # 词嵌入与 lm_head 共享 -> 用 lm_head 的值补上缺失的 embed_tokens
    for tie_src, tie_dst in (
        ("paligemma_with_expert.paligemma.lm_head.weight",
         "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"),
    ):
        if tie_src in state_dict and tie_dst not in state_dict:
            state_dict[tie_dst] = state_dict[tie_src]

    report = model.load_state_dict(state_dict, strict=False)
    missing = list(report.missing_keys)
    unexpected = list(report.unexpected_keys)
    if strict and only_keys is None and (missing or unexpected):
        raise RuntimeError(f"pi0 checkpoint mismatch: missing={missing[:6]} unexpected={unexpected[:6]}")
    return missing, unexpected


def load_pi0(
    path_or_dir: str | Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
    only_keys: list[str] | None = None,
) -> PI0Policy:
    """从 `config.json + model.safetensors` 构造策略并加载权重。"""
    root = Path(path_or_dir)
    with open(root / "config.json", encoding="utf-8") as f:
        config = PI0Config.from_dict(json.load(f))
    policy = PI0Policy(config)
    policy.to(device=device, dtype=dtype or _resolve_dtype(config.dtype))
    load_pi0_weights(policy, root, only_keys=only_keys)
    policy.eval()
    return policy
