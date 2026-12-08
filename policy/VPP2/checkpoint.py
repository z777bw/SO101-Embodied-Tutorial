import json
from pathlib import Path

from torch import nn

from .vpp2.models.wan21_14b.action_dit import ActionDiT
from .vpp2.models.wan21_14b.wan_video_dit import WanVideoDiT


def build(device="cpu", config=None, wan_dir=None):
    path = config or Path(__file__).resolve().parents[2] / "config/VPP2/libero.json"
    cfg = json.loads(Path(path).read_text())["model"]
    cfg.pop("_target_")
    if str(device) == "meta":
        action_cfg = dict(cfg["action_dit_config"])
        action_cfg["action_dim"] *= int(cfg.get("action_chunk_size", 1))
        model = nn.Module()
        model.video_expert = WanVideoDiT(**cfg["video_dit_config"])
        model.action_expert = ActionDiT(**action_cfg)
        model.proprio_encoder = nn.Linear(
            cfg["proprio_dim"], cfg["video_dit_config"]["text_dim"]
        )
        return model
    from .vpp2.libero.runtime import create_action_model

    if wan_dir is None:
        raise ValueError(
            "Pass wan_dir for the Wan2.1-I2V-14B-480P VAE, CLIP and text assets"
        )
    cfg.update(
        model_id=str(wan_dir),
        tokenizer_model_id=str(Path(wan_dir) / "google/umt5-xxl"),
        load_text_encoder=True,
        dit_checkpoint_path=None,
        action_dit_pretrained_path=None,
        skip_dit_load_from_pretrain=True,
    )
    return create_action_model(**cfg, device=device)
