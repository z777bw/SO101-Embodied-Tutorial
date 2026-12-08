"""Exercise both shards, the tied LM head, image encoding and action sampling on CPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from policy.checkpoints import load_policy, release

from .checkpoint import build


def test_tiny_action():
    path = Path(__file__).resolve().parents[2] / "config/XiaomiR0/config.json"
    cfg = json.loads(path.read_text())
    cfg.update(state_dim=6, action_dim=6, action_length=3, dtype="bfloat16")
    vlm = cfg["vlm_config"]
    vlm.update(
        image_token_id=5,
        video_token_id=6,
        vision_start_token_id=4,
        vision_end_token_id=7,
    )
    vlm["text_config"].update(
        hidden_size=32,
        intermediate_size=64,
        head_dim=8,
        vocab_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        bos_token_id=1,
        eos_token_id=2,
        dtype="float32",
    )
    vlm["vision_config"].update(
        depth=1,
        deepstack_visual_indexes=[],
        hidden_size=32,
        out_hidden_size=32,
        num_heads=4,
        intermediate_size=64,
        patch_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
    )
    cfg["dit_config"].update(
        hidden_size=32, head_dim=8, num_hidden_layers=1, num_key_value_heads=2
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps(cfg))
        torch.manual_seed(23)
        model = build(config=root / "config.json").eval()
        weights = model.state_dict()
        del weights["vlm.lm_head.weight"]
        keys = sorted(weights)
        shards = release("XiaomiR0")["files"]
        for i, file in enumerate(shards):
            save_file(
                {k: weights[k].contiguous() for k in keys[i :: len(shards)]},
                root / file,
            )
        loaded = load_policy("XiaomiR0", root)
        args = {
            "state": torch.randn(1, 1, 6, dtype=torch.bfloat16),
            "action_mask": torch.ones(1, 3, 6, dtype=torch.bfloat16),
            "input_ids": torch.tensor([[1, 4, 5, 7, 3]]),
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values": torch.randn(4, 24, dtype=torch.bfloat16),
            "num_steps": 2,
            "seed": 17,
        }
        expected = model(**args).actions
        actual = loaded(**args).actions
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.shape == (1, 3, 6) and torch.isfinite(actual).all()
        print(
            "XiaomiR0: two-shard reload reproduced all 18 sampled action values from image, text and state"
        )


if __name__ == "__main__":
    test_tiny_action()
