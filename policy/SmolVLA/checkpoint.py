from pathlib import Path

from .modeling_smolvla import SmolVLAConfig, SmolVLAPolicy

CONFIG = Path(__file__).resolve().parents[2] / "config/SmolVLA"


def build(config=CONFIG / "config.json", device="cpu"):
    from policy.checkpoints import feature_config

    cfg = feature_config(SmolVLAConfig, config)
    cfg.device = str(device)
    cfg.load_vlm_weights = False  # The released policy already contains the backbone.
    cfg.vlm_model_name = str(CONFIG / "backbone")
    return SmolVLAPolicy(cfg)
