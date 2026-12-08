"""Real SmolVLA checkpoint, deterministic action chunk vs. the pinned LeRobot reference."""

import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer

from policy.checkpoints import load_policy


@torch.inference_mode()
def compare(weights, tokenizer_dir, device):
    import gc
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Reference
    from safetensors.torch import load_model

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    text = tokenizer(
        ["pick up the cube\n"], padding="max_length", max_length=48, return_tensors="pt"
    )
    g = torch.Generator().manual_seed(12)
    batch = {
        "observation.images.camera1": torch.rand(1, 3, 256, 256, generator=g).to(
            device
        ),
        "observation.state": torch.randn(1, 6, generator=g).to(device),
        "observation.language.tokens": text.input_ids.to(device),
        "observation.language.attention_mask": text.attention_mask.bool().to(device),
    }
    model = load_policy("SmolVLA", weights, device=device)
    cfg = model.config
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g).to(device)
    actual = model.predict_action_chunk(batch, noise=noise.clone()).cpu()
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    cfg.vlm_model_name = str(tokenizer_dir)
    reference = Reference(cfg)
    load_model(reference, Path(weights) / "model.safetensors", strict=True)
    expected = (
        reference.eval()
        .to(device)
        .predict_action_chunk(batch, noise=noise.clone())
        .cpu()
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    print(
        f"SmolVLA {tuple(actual.shape)}, max absolute error {(actual - expected).abs().max().item():.3g}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument(
        "--tokenizer",
        required=True,
        help="SmolVLM2 tokenizer, processor and config directory",
    )
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    compare(args.weights, args.tokenizer, args.device)
