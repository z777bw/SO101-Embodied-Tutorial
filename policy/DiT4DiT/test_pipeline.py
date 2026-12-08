"""Exercise the LIBERO public loading and pixel-to-action path on a tiny CUDA model."""

from pathlib import Path
import json
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2_5_VLConfig, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from diffusers import (
    CosmosTransformer3DModel,
    AutoencoderKLWan,
    UniPCMultistepScheduler,
)
from omegaconf import OmegaConf
from . import ActionDiT
from .checkpoint import CONFIG
from policy.checkpoints import build_model, load_policy, release


def write_tiny_components(path):
    cfg = json.loads((CONFIG.parent / "qwen/config.json").read_text())
    cfg.update(
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        bos_token_id=1,
        eos_token_id=2,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
    )
    cfg["vision_config"].update(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=32,
        fullatt_block_indexes=[1],
    )
    Qwen2_5_VLConfig.from_dict(cfg).save_pretrained(path / "text_encoder")
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "[PAD]": 1, "cube": 2}, unk_token="[UNK]")
        ),
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    tok.chat_template = "{{ messages[-1]['content'][0]['text'] }}"
    tok.save_pretrained(path / "tokenizer")
    CosmosTransformer3DModel(
        in_channels=5,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=2,
        text_embed_dim=32,
        adaln_lora_dim=8,
        max_size=(8, 16, 16),
        use_crossattn_projection=True,
        crossattn_proj_in_channels=64,
        encoder_hidden_states_channels=32,
        extra_pos_embed_type=None,
    ).save_config(path / "transformer")
    AutoencoderKLWan(
        base_dim=8, z_dim=4, num_res_blocks=1, latents_mean=[0] * 4, latents_std=[1] * 4
    ).save_config(path / "vae")
    UniPCMultistepScheduler(
        use_flow_sigmas=True, prediction_type="flow_prediction", flow_shift=5
    ).save_config(path / "scheduler")


@torch.inference_mode()
def test_pipeline():
    torch.manual_seed(15)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_tiny_components(root)
        cfg = OmegaConf.load(CONFIG)
        cfg.framework.cosmos25.update(
            dict(extract_layer=1, max_sequence_length=8, vl_hidden_dim=32)
        )
        cfg.framework.action_model.hidden_size = 32
        cfg.framework.action_model.diffusion_model_cfg.update(
            dict(num_layers=2, cross_attention_dim=32, output_dim=32)
        )
        config_path = root / "libero.yaml"
        OmegaConf.save(cfg, config_path)
        tiny = dict(input_embedding_dim=32, num_attention_heads=4, attention_head_dim=8)
        with patch.dict(ActionDiT.DiTConfig, {"DiT-B": tiny}):
            model = build_model("DiT4DiT", config=config_path, cosmos_path=root)
            target = root / release("DiT4DiT")["files"][0]
            target.parent.mkdir(parents=True)
            torch.save(model.state_dict(), target)
            restored = load_policy(
                "DiT4DiT", root, device="cuda", config=config_path, cosmos_path=root
            )
        batch = [
            {
                "image": [Image.new("RGB", (32, 32), (22, 46, 108))],
                "lang": "cube",
                "state": np.zeros((1, 16), dtype=np.float32),
            }
        ]
        model.cuda().eval()
        torch.manual_seed(21)
        expected = model.predict_action(batch)["normalized_actions"]
        torch.manual_seed(21)
        actual = restored.predict_action(batch)["normalized_actions"]
        assert actual.shape == (1, 8, 8) and np.isfinite(actual).all()
        np.testing.assert_array_equal(expected, actual)
        print(
            f"Restored tiny DiT4DiT: pixels, text, state -> {actual.shape}, actions match"
        )


if __name__ == "__main__":
    test_pipeline()
