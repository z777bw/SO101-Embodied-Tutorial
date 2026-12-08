"""DreamDojo 2B GR1 teacher, action-conditioned rectified-flow network."""

from pathlib import Path
import json
from .action_dit import ActionChunkConditionedMinimalV1LVGDiT

CONFIG = Path(__file__).resolve().parents[2] / "config/DreamDojo/gr1_2b.json"


def build(config=CONFIG, device="cpu"):
    return ActionChunkConditionedMinimalV1LVGDiT(**json.loads(Path(config).read_text()))
