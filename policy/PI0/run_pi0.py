#!/usr/bin/env python
"""π0 的前向 / loss / 采样 demo。

    # 有 14GB 权重时（本机内存不足，会 OOM，见 README）
    python -m policy.PI0.run_pi0 --weights weights/pi0_base

    # 没有权重时：用 tiny 随机初始化跑通整条链路（默认，~17M 参数）
    python -m policy.PI0.run_pi0 --tiny

    # 也可以按 preset 建真实尺寸的随机模型（3.5B，需要 ~14GB 内存）
    python -m policy.PI0.run_pi0 --base --preset config/PI0/pi0_base.yaml

流程：分词 → 图像预处理(resize+pad→[-1,1]) → embed_prefix/embed_suffix →
联合注意力 → flow-matching loss / 10 步 Euler 采样 → 动作队列。

注意：随机权重下的动作数值没有意义，这个脚本验证的是**形状/流程/耗时**；
数值正确性由 `policy/PI0/test_parity.py` 负责（tiny 对拍 + 真实 ckpt 结构与权重抽查）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .modeling_pi0 import PI0Config, PI0Policy, load_pi0
from .paligemma import GemmaConfig, SiglipVisionConfig
from .preprocessing import PaligemmaTokenizer

TINY_GEMMA = {"width": 32, "depth": 2, "mlp_dim": 64, "num_heads": 8, "num_kv_heads": 1, "head_dim": 8, "vocab_size": 256000}
TINY_VISION = {"hidden_size": 16, "intermediate_size": 4304, "num_hidden_layers": 1, "num_attention_heads": 8, "projection_dim": 32}


def _build_policy(args) -> tuple[PI0Policy, str]:
    weights = Path(args.weights) if args.weights else None
    if weights is not None and (weights / "model.safetensors").exists():
        print(f"model   : 真实权重 {weights}")
        t0 = time.time()
        policy = load_pi0(weights, device=args.device, dtype=torch.float32)
        print(f"          加载耗时 {time.time() - t0:.1f}s，参数 {sum(p.numel() for p in policy.parameters()):,}")
        return policy, "real weights"

    if not args.base:
        cfg = PI0Config(
            chunk_size=args.chunk_size,
            n_action_steps=args.chunk_size,
            image_resolution=(224, 224),
            num_inference_steps=2,
            device=args.device,
        )
        policy = PI0Policy(
            cfg,
            vlm_config=GemmaConfig(**TINY_GEMMA),
            expert_config=GemmaConfig(**TINY_GEMMA),
            vision_config=SiglipVisionConfig(image_size=224, patch_size=14, **TINY_VISION),
        ).to(args.device)
        return policy, "tiny random"

    cfg = PI0Config.from_yaml(args.preset)
    cfg.chunk_size = args.chunk_size
    cfg.n_action_steps = args.chunk_size
    cfg.num_inference_steps = args.steps
    cfg.device = args.device
    print(f"model   : 随机初始化（{args.preset}，约 3.5B 参数 / 14GB fp32）")
    policy = PI0Policy(cfg).to(args.device)
    return policy, "base random"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=None, help="权重目录（含 config.json + model.safetensors）")
    parser.add_argument("--preset", default="config/PI0/pi0_base.yaml")
    parser.add_argument("--tokenizer", default="weights/pi0_tokenizer/paligemma_tokenizer.model")
    parser.add_argument("--task", default="pick up the cube and put it in the bowl")
    parser.add_argument("--tiny", action="store_true", help="小模型随机初始化（默认行为）")
    parser.add_argument("--base", action="store_true", help="按 --preset 建 3.5B 随机模型（需要 ~14GB 内存）")
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--steps", type=int, default=10, help="Euler 采样步数")
    parser.add_argument("--cameras", type=int, default=3, help="相机数量（pi0_base 是 3）")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    if args.weights is None and not args.base:
        print("提示: 未给 --weights 也没给 --base，默认用 tiny 随机模型跑通流程")

    torch.manual_seed(0)
    policy, mode = _build_policy(args)
    cfg = policy.config
    policy.eval()
    print(f"device  : {args.device}   模式: {mode}")
    print(f"params  : {sum(p.numel() for p in policy.parameters()):,}")

    # ---------------- 输入 ----------------
    tokenizer = PaligemmaTokenizer(args.tokenizer, max_len=cfg.tokenizer_max_length)
    lang = tokenizer([args.task])
    print(f"\ntask    : {args.task!r}")
    print(f"tokens  : {lang['observation.language.tokens'].shape} valid={int(lang['observation.language.attention_mask'].sum())}")

    h, w = cfg.image_resolution
    images = [torch.rand(1, 3, h, w, device=args.device) for _ in range(args.cameras)]
    state = torch.randn(1, cfg.max_state_dim, device=args.device)
    print(f"images  : {len(images)} x {tuple(images[0].shape)}  range=[0,1]")
    print(f"state   : {tuple(state.shape)}")

    batch = {
        **{f"observation.images.cam{i}": img for i, img in enumerate(images)},
        "observation.state": state,
        **{k: v.to(args.device) for k, v in lang.items()},
    }
    cfg.input_features = {
        f"observation.images.cam{i}": {"type": "VISUAL", "shape": [3, h, w]} for i in range(args.cameras)
    } | {"observation.state": {"type": "STATE", "shape": [cfg.max_state_dim]}}

    # ---------------- 一次训练前向（loss） ----------------
    batch["action"] = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=args.device)
    policy.train()
    t0 = time.time()
    loss, _info = policy(batch)
    print(f"\ntrain loss = {loss.item():.4f}  ({(time.time() - t0) * 1000:.0f} ms)  随机权重下无意义，只看流程")

    # ---------------- 推理：动作块 ----------------
    policy.eval()
    batch.pop("action")
    t0 = time.time()
    with torch.no_grad():
        actions = policy.predict_action_chunk(batch)
    dt = time.time() - t0
    print(
        f"chunk   : {tuple(actions.shape)}  ({args.steps} 步 Euler，{dt * 1e3:.0f} ms，"
        f"{dt / max(args.steps, 1) * 1e3:.0f} ms/step)"
    )
    print(f"第一步   : {[round(v, 4) for v in actions[0, 0, :4].tolist()]} ...")
    print(f"动作范围 : [{actions.min():.3f}, {actions.max():.3f}]")

    # ---------------- 动作队列 ----------------
    policy.reset()
    print("\nselect_action x3（队列内复用同一次前向）:")
    for i in range(3):
        a = policy.select_action(dict(batch))
        print(f"  step {i}: {tuple(a.shape)} {[round(v, 4) for v in a[0, :4].tolist()]}")

    print(
        "\n说明：随机权重只验证形状/流程/耗时；数值正确性见 policy/PI0/test_parity.py"
        "（tiny 对拍 + 真实 ckpt 结构校验 + 权重抽查）。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
