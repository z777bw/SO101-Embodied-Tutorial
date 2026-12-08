from pathlib import Path
from .configuration_prismatic import OpenVLAConfig
from .modeling_prismatic import OpenVLAForActionPrediction

CONFIG = Path(__file__).resolve().parents[2] / "config/OpenVLA/config.json"


def build(config=CONFIG, device="cpu"):
    cfg = OpenVLAConfig.from_json_file(str(config))
    if str(device) == "meta":
        # timm reads the scalar drop-path schedule during construction.
        import torch
        from accelerate import init_empty_weights

        with torch.device("cpu"), init_empty_weights():
            return OpenVLAForActionPrediction(cfg)
    return OpenVLAForActionPrediction(cfg)
