"""SO101 单帧离线推理。输入标定单位及六轴顺序必须与训练数据一致。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from policy.checkpoints import load_policy

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


@torch.inference_mode()
def predict(policy, tokenizer, images, state, task, stats):
    """RGB images are keyed by the camera feature names recorded during training."""
    modes = policy.config.normalization_mapping
    if (
        modes["ACTION"] != "MEAN_STD"
        or modes["STATE"] != "MEAN_STD"
        or modes["VISUAL"] != "IDENTITY"
    ):
        raise ValueError(
            "This runner expects MEAN_STD state/actions and IDENTITY images"
        )
    if tuple(policy.config.action_feature.shape) != (6,):
        raise ValueError("Expected a SO101 six-joint action head")
    configured = policy.config.image_features.keys()
    if not images or images.keys() - configured:
        raise ValueError(
            f"Provide at least one RGB image using names from {list(configured)}"
        )
    device = next(policy.parameters()).device
    text = tokenizer(
        [task.rstrip("\n") + "\n"],
        padding="max_length",
        truncation=True,
        max_length=policy.config.tokenizer_max_length,
        return_tensors="pt",
    )

    def vector(key, field):
        value = torch.tensor(stats[key][field], dtype=torch.float32, device=device)
        if value.shape != (6,):
            raise ValueError(f"Expected six joint statistics in {key}.{field}")
        return value

    state = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, 6)
    batch = {
        "observation.state": (state - vector("observation.state", "mean"))
        / (vector("observation.state", "std") + 1e-8),
        "observation.language.tokens": text.input_ids.to(device),
        "observation.language.attention_mask": text.attention_mask.bool().to(device),
    }
    for key, image in images.items():
        rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        batch[key] = rgb.unsqueeze(0).to(device, dtype=torch.float32) / 255
    chunk = policy.predict_action_chunk(batch)[0]
    return (chunk * vector("action", "std") + vector("action", "mean")).cpu()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument(
        "--stats", type=Path, required=True, help="匹配训练数据的 meta/stats.json"
    )
    p.add_argument(
        "--image", action="append", required=True, metavar="FEATURE=RGB_FILE"
    )
    p.add_argument("--state", nargs=6, type=float, required=True, metavar="JOINT")
    p.add_argument("--task", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    images = {}
    for item in args.image:
        key, path = item.split("=", 1)
        with Image.open(path) as image:
            images[key] = image.convert("RGB")
    model = load_policy(
        "SmolVLA", args.weights, config=args.weights / "config.json", device=args.device
    )
    chunks = predict(
        model,
        AutoTokenizer.from_pretrained(args.tokenizer),
        images,
        args.state,
        args.task,
        json.loads(args.stats.read_text()),
    )
    print(json.dumps({"joint_names": JOINTS, "action_chunk": chunks.tolist()}))
