from pathlib import Path
import torch
import yaml
from .action_dit import ActionDiT
from .wan_video_dit import WanVideoDiT
from .mot import MoT
from .fastwam import FastWAM

CONFIG = Path(__file__).resolve().parents[2] / "config/FastWAM/libero.yaml"


class ReleasedWeights(torch.nn.Module):
    """The two state dictionaries written by FastWAM.save_checkpoint."""

    def __init__(self, config):
        super().__init__()
        video = WanVideoDiT(**config["video_dit_config"])
        action = ActionDiT(**config["action_dit_config"])
        self.mot = MoT({"video": video, "action": action})
        self.proprio_encoder = torch.nn.Linear(
            config["proprio_dim"], config["action_dit_config"]["text_dim"]
        )


def build(config=CONFIG, device="cpu", load_text_encoder=True):
    cfg = yaml.safe_load(Path(config).read_text())
    if str(device) == "meta":
        return ReleasedWeights(cfg)
    cfg["load_text_encoder"] = load_text_encoder
    return FastWAM.from_wan22_pretrained(
        **cfg, device=device, torch_dtype=torch.bfloat16
    )
