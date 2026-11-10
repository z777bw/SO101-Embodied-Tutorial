#!/usr/bin/env python
"""π0 的预处理：图像（resize+pad / [-1,1]）、语言 prompt（Paligemma SentencePiece）、
state/action 归一化。

三件事都对齐 openpi / lerobot：
  * 图像：`[0,1]` 的 (B,C,H,W) -> 长宽比不变 resize 到 224 -> 居中补 0 -> `*2-1`；
  * 文本：`prompt.strip().replace("_"," ").replace("\\n"," ")`，`encode(add_bos=True)` 后
    再接一个 `encode("\\n")`（openpi 的"回答开始"标记），右补 0 到 `max_len`；
  * 归一化：MEAN_STD（π0 的 `normalization_mapping` 里 STATE/ACTION 都是 MEAN_STD）。

tokenizer 用 `sentencepiece` 读 `paligemma_tokenizer.model`（openpi 也是这么做的，
文件在 `gs://big_vision/paligemma_tokenizer.model`，4.2MB，公开可下）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .modeling_pi0 import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    PI0Config,
    resize_with_pad,
)

__all__ = [
    "PI0Normalizer",
    "PaligemmaTokenizer",
    "build_batch",
    "load_dataset_stats",
    "preprocess_image",
    "resize_with_pad",
]

TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"


# ---------------------------------------------------------------------------
# 图像
# ---------------------------------------------------------------------------
def preprocess_image(image: Tensor, resolution: tuple[int, int] = (224, 224)) -> Tensor:
    """单张/一批图像 (B,C,H,W) 或 (C,H,W)，[0,1] -> [-1,1] 的 (B,C,H,W)。"""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(torch.float32)
    channels_first = image.shape[1] == 3
    if channels_first:
        image = image.permute(0, 2, 3, 1)
    if tuple(image.shape[1:3]) != tuple(resolution):
        image = resize_with_pad(image, *resolution)
    image = image * 2.0 - 1.0
    return image.permute(0, 3, 1, 2) if channels_first else image


# ---------------------------------------------------------------------------
# 文本
# ---------------------------------------------------------------------------
class PaligemmaTokenizer:
    """与 openpi `PaligemmaTokenizer` 相同的 prompt 拼装与 padding 规则。

    π0 的 prompt 形如 `"Insert the peg into the socket.\n"`：
    先 `encode(text, add_bos=True)`，再单独 `encode("\n")` 作为"开始输出"的标记。
    """

    def __init__(self, model_path: str | Path, max_len: int = 48):
        try:
            import sentencepiece
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PaligemmaTokenizer needs the `sentencepiece` package: pip install sentencepiece"
            ) from exc

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"tokenizer model not found: {path}\n"
                f"下载：curl -L -o {path} {TOKENIZER_URL}"
            )
        with open(path, "rb") as f:
            self._sp = sentencepiece.SentencePieceProcessor(model_proto=f.read())
        self.max_len = max_len

    def tokenize(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        tokens = self._sp.encode(cleaned, add_bos=True) + self._sp.encode("\n")
        tokens = list(tokens)
        if len(tokens) < self.max_len:
            mask = [True] * len(tokens) + [False] * (self.max_len - len(tokens))
            tokens = tokens + [0] * (self.max_len - len(tokens))
        else:
            tokens = tokens[: self.max_len]
            mask = [True] * self.max_len
        return np.asarray(tokens, dtype=np.int64), np.asarray(mask, dtype=bool)

    def __call__(self, prompts: list[str]) -> dict[str, Tensor]:
        encoded = [self.tokenize(p) for p in prompts]
        tokens = torch.from_numpy(np.stack([e[0] for e in encoded]))
        masks = torch.from_numpy(np.stack([e[1] for e in encoded]))
        return {OBS_LANGUAGE_TOKENS: tokens, OBS_LANGUAGE_ATTENTION_MASK: masks}


# ---------------------------------------------------------------------------
# 归一化
# ---------------------------------------------------------------------------
class PI0Normalizer:
    """MEAN_STD 归一化（图像 IDENTITY，state/action 用数据集统计量）。

    与 lerobot `normalize_processor` 的公式一致：`(x - mean) / (std + eps)`，
    反归一化 `x * std + mean`。
    """

    def __init__(self, config: PI0Config, stats: dict[str, dict], *, eps: float = 1e-8):
        self.config = config
        self.eps = eps
        self.stats: dict[str, dict[str, Tensor]] = {}
        for key, stat in stats.items():
            self.stats[key] = {name: torch.as_tensor(value, dtype=torch.float32) for name, value in stat.items()}

    @classmethod
    def from_dataset_stats(cls, config: PI0Config, dataset_stats: dict[str, dict]) -> PI0Normalizer:
        known = set(config.input_features) | set(config.output_features)
        return cls(config, {k: v for k, v in dataset_stats.items() if k in known})

    def _apply(self, tensor: Tensor, key: str, inverse: bool) -> Tensor:
        if key not in self.stats:
            return tensor
        stat = self.stats[key]
        if "mean" not in stat or "std" not in stat:
            return tensor
        mean = stat["mean"].to(device=tensor.device, dtype=tensor.dtype)
        std = stat["std"].to(device=tensor.device, dtype=tensor.dtype)
        return tensor * std + mean if inverse else (tensor - mean) / (std + self.eps)

    def normalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        out = dict(batch)
        for key in list(self.config.input_features) + list(self.config.output_features):
            if key in out and key in self.stats:
                out[key] = self._apply(out[key], key, inverse=False)
        return out

    def unnormalize_actions(self, actions: Tensor) -> Tensor:
        return self._apply(actions, ACTION, inverse=True)


def load_dataset_stats(root: str | Path) -> dict[str, dict]:
    """读 LeRobot v3 数据集的 `meta/stats.json`。"""
    return json.loads((Path(root) / "meta" / "stats.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 拼 batch
# ---------------------------------------------------------------------------
def build_batch(
    config: PI0Config,
    sample: dict,
    tokenizer: PaligemmaTokenizer,
    normalizer: PI0Normalizer | None = None,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """把一条数据样本整理成 π0 的 batch。

    sample 需要包含：
        observation.images.<cam>  (C, H, W) float32 [0,1]
        observation.state         (state_dim,)
        task                      str
        action                    (chunk_size, action_dim)   # 推理时不需要
    """
    batch: dict[str, Tensor] = {}
    for key in config.image_features:
        if key not in sample:
            continue
        img = torch.as_tensor(np.ascontiguousarray(sample[key]), dtype=dtype, device=device)
        if img.max() > 1.0 + 1e-6:  # uint8 进来的情况
            img = img / 255.0
        batch[key] = preprocess_image(img, config.image_resolution)

    state = torch.as_tensor(sample[OBS_STATE], dtype=dtype, device=device)
    if state.ndim == 1:
        state = state.unsqueeze(0)
    batch[OBS_STATE] = state

    batch.update(tokenizer([sample["task"]]))

    if ACTION in sample:
        action = torch.as_tensor(sample[ACTION], dtype=dtype, device=device)
        batch[ACTION] = action.unsqueeze(0) if action.ndim == 2 else action

    if normalizer is not None:
        batch = normalizer.normalize(batch)  # 图像映射是 IDENTITY，保持 [-1,1]
    return {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in batch.items()}
