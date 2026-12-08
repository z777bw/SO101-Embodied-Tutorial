import json
from pathlib import Path

from .models.motus import Motus, MotusConfig


def build(device="cpu", vae_path=None, config=None):
    root = Path(__file__).resolve().parents[2] / "config/Motus"
    if str(device) != "meta" and (vae_path is None or not Path(vae_path).is_file()):
        raise FileNotFoundError("Pass vae_path pointing to Wan2.2_VAE.pth")
    raw = json.loads(Path(config or root / "config.json").read_text())
    common = dict(raw["common"])
    common["action_state_dim"] = common.pop("state_dim")
    cfg = MotusConfig(
        **common,
        action_expert_dim=raw["action_expert"]["hidden_size"],
        action_expert_ffn_dim_multiplier=raw["action_expert"]["ffn_dim_multiplier"],
        und_expert_hidden_size=raw["und_expert"]["hidden_size"],
        und_expert_ffn_dim_multiplier=raw["und_expert"]["ffn_dim_multiplier"],
        und_expert_norm_eps=raw["und_expert"]["norm_eps"],
        vlm_adapter_input_dim=raw["und_expert"]["vlm"]["input_dim"],
        vlm_adapter_projector_type=raw["und_expert"]["vlm"]["projector_type"],
        wan_config_path=str(root / "wan"),
        vae_path=str(vae_path),
        vlm_checkpoint_path=str(root / "qwen"),
        batch_size=1,
        load_pretrained_backbones=False,
    )
    return Motus(cfg, device=device)
