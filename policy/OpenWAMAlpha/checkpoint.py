from pathlib import Path

import torch
from omegaconf import OmegaConf

from .openwam.model import build_architecture, resolve_architecture_config


def build(device="cpu", config=None, asset_dir=None):
    path = Path(
        config
        or Path(__file__).resolve().parents[2] / "config/OpenWAMAlpha/config.yaml"
    )
    cfg = OmegaConf.load(path)
    arch = resolve_architecture_config(cfg.model)
    params = dict(arch.params)
    video = OmegaConf.to_container(cfg.model.video_backbone, resolve=True)
    if str(device) == "meta":
        video.pop("tokenizer")
    params["video_backbone"] = dict(
        video,
        _source=video,
        _build_device=str(device),
        _ckpt_dir=str(asset_dir or path.parent),
    )
    with torch.device(device):
        model = build_architecture(arch.registry_name, params)
    return model.to(device=device, dtype=torch.bfloat16)
