from pathlib import Path
from .base_vla import VLA, VLAConfig

CONFIG = Path(__file__).resolve().parents[2] / "config/DreamZero/config.json"


def build(config=CONFIG, device="cpu"):
    return VLA(VLAConfig.from_json_file(str(config)))
