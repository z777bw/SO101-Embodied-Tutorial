"""Construct the released π0.5 policy from its feature and architecture config."""

from pathlib import Path

from .modeling_pi05 import PI05Config, PI05Policy

CONFIG = Path(__file__).resolve().parents[2] / "config/PI05/config.json"


def build(config=CONFIG, device="cpu"):
    from policy.checkpoints import feature_config

    cfg = feature_config(PI05Config, config)
    cfg.device = str(device)
    return PI05Policy(cfg)
