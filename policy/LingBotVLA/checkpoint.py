import json
from pathlib import Path
from types import SimpleNamespace
from .modeling_lingbot_vla import LingbotVlaPolicy

CONFIG = Path(__file__).resolve().parents[2] / "config/LingBotVLA/config.json"


def build(config=CONFIG, device="cpu"):
    settings = json.loads(Path(config).read_text())
    settings.update(
        tokenizer_path=str(CONFIG.parent / "qwen"),
        attention_implementation="eager",
        freeze_vision_encoder=True,
        train_expert_only=False,
        train_state_proj=True,
        adanorm_time=True,
        use_cache=True,
        num_steps=10,
        loss_type="l2",
    )
    return LingbotVlaPolicy(SimpleNamespace(**settings), eval=True)
