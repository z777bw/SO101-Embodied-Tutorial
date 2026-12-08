from pathlib import Path

from policy.checkpoints import feature_config

from .configuration_vla_jepa import VLAJEPAConfig
from .modeling_vla_jepa import VLAJEPAPolicy


def build(device="cpu", config=None, qwen_processor=None, video_processor=None):
    root = Path(__file__).resolve().parents[2] / "config/VLAJEPA"
    cfg = feature_config(VLAJEPAConfig, config or root / "config.json")
    cfg.device = str(device)
    if qwen_processor:
        cfg.qwen_model_name = str(qwen_processor)
    if video_processor:
        cfg.jepa_encoder_name = str(video_processor)
    return VLAJEPAPolicy(cfg).to(device)
