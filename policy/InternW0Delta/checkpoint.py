from pathlib import Path

import yaml
from torch import nn

from .wam.model.backbones.wan22.wan_video_dit import WanVideoDiT
from .wam.model.modules.experts.action_dit import ActionDiT
from .wam.model.modules.memory.proprio_encoder import ProprioContextEncoder
from .wam.model.modules.mot.mixture_of_transformers import MoT


def build(device="cpu", config=None, vlm_dir=None, **overrides):
    root = Path(__file__).resolve().parents[2] / "config/InternW0Delta"
    cfg = yaml.safe_load(Path(config or root / "config.yaml").read_text())
    cfg.pop("_target_")
    cfg.update(overrides)
    if str(device) != "meta":
        from .wam.model.factory import create_wam

        if vlm_dir is not None:
            cfg["understanding"]["vlm_model_path"] = str(vlm_dir)
        return create_wam(**cfg, device=device)
    video = WanVideoDiT(**cfg["video_dit_config"])
    action = ActionDiT(**cfg["action_dit_config"])
    # Released action-conditioning interface width for the frozen RynnBrain1.1-2B.
    context_dim = 2048
    action.configure_vlm_conditioning(context_dim=context_dim)
    future = cfg["future_delta"]
    height, width = future["video_size"]
    pt, ph, pw = video.patch_size
    # Wan2.2 TI2V compresses the spatial axes by 16 and the time axis by 4.
    video.configure_future_delta_queries(
        num_tokens=(height // 16 // ph) * (width // 16 // pw) * future["num_views"],
        patch_dim=video.in_dim * pt * ph * pw,
        num_future_delta_frames=(future["num_frames"] - 1)
        // future["action_video_freq_ratio"]
        // 4,
    )
    model = nn.Module()
    model.mot = MoT(
        mixtures={"video": video, "action": action},
        mot_checkpoint_mixed_attn=cfg["mot_checkpoint_mixed_attn"],
    )
    model.proprio_encoder = ProprioContextEncoder(
        cfg["proprio_dim"], cfg["video_dit_config"]["text_dim"]
    )
    model.action_proprio_encoder = ProprioContextEncoder(
        cfg["proprio_dim"], context_dim
    )
    return model
