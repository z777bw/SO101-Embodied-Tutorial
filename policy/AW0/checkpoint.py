from pathlib import Path

import yaml

from .agenticwam.models.cosmos_mot.build import create_agenticwam_cosmos


def build(device="cpu", config=None, vae_path=None, sdar_dir=None, qwen_dir=None):
    root = Path(__file__).resolve().parents[2] / "config/AW0"
    cfg = yaml.safe_load(Path(config or root / "config.yaml").read_text())
    cfg.pop("_target_")
    if str(device) != "meta" and not all((vae_path, sdar_dir, qwen_dir)):
        raise ValueError(
            "Pass vae_path, sdar_dir and qwen_dir for AW-0's separate base assets"
        )
    cfg.update(
        wan_vae_path=vae_path,
        code_model_name=str(sdar_dir or root / "sdar"),
        code_vision_path=str(qwen_dir or root / "qwen"),
    )
    return create_agenticwam_cosmos(**cfg, device=device)
