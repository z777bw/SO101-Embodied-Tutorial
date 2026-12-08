"""Exercise both experts and the Qwen vision path at small scale on CPU."""

import argparse
import ast
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from torch.nn import functional as F

from . import modeling_lingbot_vla as model
from .checkpoint import CONFIG, build


def test_tiny(checkout=None):
    torch.manual_seed(14)
    q = torch.randn(2, 5, 4, 8)
    k, v = torch.randn(2, 6, 2, 8), torch.randn(2, 6, 2, 8)
    mask = torch.ones(2, 5, 6, dtype=torch.bool)
    mask[:, :, -1] = False
    out = model.our_eager_attention_forward(q, k, v, mask)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask[:, None],
        enable_gqa=True,
    )
    torch.testing.assert_close(out, ref.transpose(1, 2).reshape_as(out))

    config = json.loads((CONFIG.parent / "qwen/config.json").read_text())
    config.update(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
    )
    config["vision_config"].update(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=32,
        fullatt_block_indexes=[1],
    )
    original = model.QwenvlWithExpertConfig
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "config.json").write_text(json.dumps(config))

        def tiny_config(**values):
            cfg = original(**dict(values, tokenizer_path=tmp))
            expert = cfg.qwen_expert_config
            expert.hidden_size, expert.intermediate_size = 32, 64
            expert.num_hidden_layers, expert.num_attention_heads = 2, 4
            expert.num_key_value_heads, expert.head_dim, expert.vocab_size = 2, 8, 128
            return cfg

        with patch.object(model, "QwenvlWithExpertConfig", side_effect=tiny_config):
            policy = build().float().eval()
        policy.config.n_action_steps = 4
        images = torch.randn(1, 2, 16, 2 * 3 * 14 * 14)
        mask = torch.tensor([[True, False]])
        tokens = torch.tensor([[1, 2, 3]])
        state = torch.randn(1, 75)
        noise = torch.randn(1, 4, 75)
        out = policy.predict_action_chunk(
            images, mask, tokens, tokens.bool(), state, noise=noise.clone(), num_steps=2
        )
        assert out.shape == noise.shape and out.isfinite().all()
        if checkout is not None:
            # Keep the same tiny eager vision/language layers. Independently run the
            # original joint-expert forward, prefix/suffix packing and flow sampler.
            source = (
                Path(checkout) / "lingbotvla/models/vla/pi0/modeling_lingbot_vla.py"
            )
            tree = ast.parse(source.read_text())
            tree.body = [
                c
                for c in tree.body
                if isinstance(c, ast.ClassDef)
                and c.name in {"FlowMatching", "QwenvlWithExpertModel"}
            ]
            namespace = vars(model).copy()
            exec(compile(tree, str(source), "exec"), namespace)
            reference = copy.deepcopy(policy.model)
            reference.__class__ = namespace["FlowMatching"]
            reference.qwenvl_with_expert.__class__ = namespace["QwenvlWithExpertModel"]
            expected = reference.sample_actions(
                images,
                mask,
                tokens,
                tokens.bool(),
                state,
                noise=noise.clone(),
                num_steps=2,
            )
            torch.testing.assert_close(out, expected)
            print(
                f"Upstream joint experts and sampler: max absolute error {(out - expected).abs().max().item():.3g}"
            )
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            policy.to(device="cuda", dtype=torch.bfloat16)
            actions_gpu = policy.predict_action_chunk(
                images.cuda().bfloat16(),
                mask.cuda(),
                tokens.cuda(),
                tokens.bool().cuda(),
                state.cuda().bfloat16(),
                num_steps=2,
            )
            assert actions_gpu.shape == noise.shape and actions_gpu.isfinite().all()
        print(
            f"Grouped attention matches SDPA; vision + language + state -> {tuple(out.shape)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", nargs="?")
    with torch.inference_mode():
        test_tiny(parser.parse_args().checkout)
