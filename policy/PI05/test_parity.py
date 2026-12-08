"""Tiny π0.5 loss and Euler sampler parity with LeRobot, including a masked camera."""

from unittest.mock import patch
import torch

from . import modeling_pi05 as local


def tiny(module):
    from transformers import GemmaConfig, PaliGemmaConfig

    spec = module.GemmaConfig(
        width=32, depth=2, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=8
    )
    policy_config = module.PI05Config(
        device="cpu",
        dtype=torch.float32,
        chunk_size=4,
        n_action_steps=4,
        max_action_dim=6,
        num_inference_steps=2,
        image_resolution=(28, 28),
    )
    pali = module.PaliGemmaForConditionalGenerationWithPiGemma

    def small_pali(config):
        cfg = config
        cfg.text_config.vocab_size = 128
        cfg.vision_config.hidden_size = 32
        cfg.vision_config.intermediate_size = 64
        cfg.vision_config.projection_dim = 32
        cfg.vision_config.num_attention_heads = 4
        cfg.vision_config.num_hidden_layers = 1
        return pali(cfg)

    def small_expert(**values):
        return GemmaConfig(**dict(values, vocab_size=128))

    with (
        patch.object(module, "get_gemma_config", return_value=spec),
        patch.object(
            module,
            "CONFIG_MAPPING",
            {"paligemma": PaliGemmaConfig, "gemma": small_expert},
        ),
        patch.object(
            module, "PaliGemmaForConditionalGenerationWithPiGemma", small_pali
        ),
    ):
        return module.PI05Pytorch(policy_config).eval()


@torch.inference_mode()
def test_tiny():
    from lerobot.policies.pi05 import modeling_pi05 as upstream

    torch.manual_seed(19)
    model, reference = tiny(local), tiny(upstream)
    model.load_state_dict(reference.state_dict(), strict=True)
    images = [torch.randn(2, 3, 28, 28) for _ in range(2)]
    valid = [torch.tensor([True, True]), torch.tensor([False, True])]
    prefix = (
        images,
        valid,
        torch.randint(0, 128, (2, 5)),
        torch.ones(2, 5, dtype=torch.bool),
    )
    action, noise = torch.randn(2, 4, 6), torch.randn(2, 4, 6)
    time = torch.tensor([0.25, 0.75])
    for label, left, right in (
        (
            "flow loss",
            model(*prefix, action, noise, time),
            reference(*prefix, action, noise, time),
        ),
        (
            "sample",
            model.sample_actions(*prefix, noise=noise.clone()),
            reference.sample_actions(*prefix, noise=noise.clone()),
        ),
    ):
        torch.testing.assert_close(left, right)
        print(f"{label}: max absolute error {(left - right).abs().max().item():.3g}")


if __name__ == "__main__":
    test_tiny()
