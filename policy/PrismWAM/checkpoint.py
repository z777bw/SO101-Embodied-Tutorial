from pathlib import Path

import torch
import yaml
from torch import nn

from .prismwam.models.wan22.action_dit import ActionDiT
from .prismwam.models.wan22.rgb_depth_action import MoT, PrismWAMRGBDepthAction
from .prismwam.models.wan22.wan_video_dit import WanVideoDiT


def build(device="cpu", config=None, asset_dir=None):
    path = Path(
        config or Path(__file__).resolve().parents[2] / "config/PrismWAM/config.yaml"
    )
    cfg = yaml.safe_load(path.read_text())["model"]
    cfg.pop("_target_")
    if str(device) == "meta":
        rgb = WanVideoDiT(**cfg["rgb_dit_config"])
        depth = WanVideoDiT(**cfg["depth_dit_config"])
        action = ActionDiT(**cfg["action_dit_config"])
        PrismWAMRGBDepthAction._share_visual_blocks(rgb_expert=rgb, depth_expert=depth)
        model = nn.Module()
        model.mot = MoT(
            mixtures={"rgb": rgb, "video": depth, "action": action},
            mot_checkpoint_mixed_attn=cfg["mot_checkpoint_mixed_attn"],
        )
        model.proprio_encoder = nn.Linear(
            cfg["proprio_dim"], cfg["depth_dit_config"]["text_dim"]
        )
        return model
    from .prismwam.models.wan22.rgb_depth_action_depth_parent import (
        create_prismwam_rgb_depth_action,
    )

    for key in ("rgb_vae_checkpoint_path", "depth_vae_checkpoint_path"):
        cfg[key] = str(Path(asset_dir or path.parent) / cfg[key])
    return create_prismwam_rgb_depth_action(
        **cfg, device=device, model_dtype=torch.bfloat16
    )
