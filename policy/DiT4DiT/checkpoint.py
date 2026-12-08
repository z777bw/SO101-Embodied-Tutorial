from pathlib import Path
from types import SimpleNamespace
from omegaconf import OmegaConf
from .modeling_dit4dit import DiT4DiT

CONFIG = Path(__file__).resolve().parents[2] / "config/DiT4DiT/libero.yaml"


def build(config=CONFIG, device="cpu", cosmos_path=None):
    cfg = OmegaConf.load(config)
    if str(device) != "meta":
        if cosmos_path is None:
            raise ValueError(
                "Pass cosmos_path pointing to the Cosmos-Predict2.5-2B Diffusers directory."
            )
        cfg.framework.cosmos25.base_model = str(cosmos_path)
        return DiT4DiT(cfg)

    from diffusers import AutoencoderKLWan, CosmosTransformer3DModel
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    components = SimpleNamespace(
        text_encoder=Qwen2_5_VLForConditionalGeneration(
            Qwen2_5_VLConfig.from_pretrained(CONFIG.parent / "qwen")
        ),
        transformer=CosmosTransformer3DModel(
            in_channels=17,
            num_attention_heads=16,
            extra_pos_embed_type=None,
            use_crossattn_projection=True,
            crossattn_proj_in_channels=100352,
            rope_scale=(1.0, 3.0, 3.0),
        ),
        vae=AutoencoderKLWan(),
        scheduler=None,
        tokenizer=None,
    )
    return DiT4DiT(cfg, components=components)
