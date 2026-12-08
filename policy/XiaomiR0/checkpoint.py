from pathlib import Path

from .configuration_mibot import MiBoTConfig
from .modeling_mibot import MiBoTForActionGeneration


def build(device="cpu", config=None):
    path = config or Path(__file__).resolve().parents[2] / "config/XiaomiR0/config.json"
    cfg = MiBoTConfig.from_json_file(str(path))
    # The published inference recipe requests BF16 for every submodel, including the KV cache.
    for subconfig in (
        cfg.vlm_config,
        cfg.vlm_config.text_config,
        cfg.vlm_config.vision_config,
        cfg.dit_config,
    ):
        subconfig.dtype = cfg.dtype
    return MiBoTForActionGeneration._from_config(cfg).to(device)
