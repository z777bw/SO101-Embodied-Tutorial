#!/usr/bin/env python
"""π0 抽取实现的三层验证（不下载 14GB 权重也能跑）。

1. `--tiny`      tiny 配置 + 同一份权重，与 lerobot 的 `PI0Pytorch` 逐段对拍
                 （embed_prefix / embed_suffix / 联合前向 loss / sample_actions / select_action）；
2. `--structure` 用 HTTP Range 只读 `model.safetensors` 的 header，把模型建在 meta device 上，
                 与官方 ckpt 的 777 个张量名/形状逐一比对（不占内存）；
3. `--spot`      按 header 里的字节偏移只拉几个张量（几 MB），`assign=True` 灌进 meta 模型，
                 验证"名字 -> 模块 -> 数值"这条链路。

本机 15GB 内存（可用 ~3GB）/ 6GB 显存装不下 14GB fp32 权重，所以完整权重不做端到端前向。

注意：tiny 测试必须在构造参考模型**之前**确认 lerobot 的尺寸补丁真的生效，否则会按
gemma_2b + gemma_300m 建出 3B 模型把机器打死（这里用断言 + 参数量上限双重保护）。
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys

import torch

from .modeling_pi0 import PI0, PI0Config, PI0Policy
from .paligemma import (
    GemmaConfig,
    SiglipVisionConfig,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)

HF_REPO = "lerobot/pi0_base"
HF_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/model.safetensors"

# 比真实模型小 3 个数量级：整个 tiny 模型约 17M 参数（大头是两个 257152 词表的 lm_head）
TINY = {"width": 32, "depth": 2, "mlp_dim": 64, "num_heads": 8, "num_kv_heads": 1, "head_dim": 8, "vocab_size": 256000}
TINY_VISION = {
    "hidden_size": 16,
    "intermediate_size": 4304,
    "num_hidden_layers": 1,
    "num_attention_heads": 8,
    "projection_dim": 32,
}
IMAGE_SIZE = 28
MAX_REF_PARAMS = 50_000_000  # 硬上限：参考模型超过这个数说明补丁没生效，直接中止
IMG_TOL = 1e-5  # 图像路径的 conv 归约顺序不同，源头 ~5e-8，过几层后放大到 ~2e-6


def _tiny_gemma() -> GemmaConfig:
    return GemmaConfig(**TINY)


def _tiny_vision() -> SiglipVisionConfig:
    return SiglipVisionConfig(image_size=IMAGE_SIZE, patch_size=14, **TINY_VISION)


def _tiny_pi0_config() -> PI0Config:
    return PI0Config(
        chunk_size=4,
        n_action_steps=4,
        max_state_dim=6,
        max_action_dim=4,
        num_inference_steps=2,
        image_resolution=(IMAGE_SIZE, IMAGE_SIZE),
        dtype="float32",
        device="cpu",
    )


def _compare(name: str, mine: torch.Tensor, ref: torch.Tensor, tol: float = 0.0) -> None:
    if mine.shape != ref.shape:
        raise AssertionError(f"{name}: shape {tuple(mine.shape)} vs {tuple(ref.shape)}")
    diff = (mine.double() - ref.double()).abs().max().item()
    status = "OK " if diff <= tol else "BAD"
    print(f"  [{status}] {name:<28} max|diff|={diff:.3e}  shape={tuple(mine.shape)}")
    if diff > tol:
        raise AssertionError(f"{name}: diff {diff:.3e} > {tol:.3e}")


# ---------------------------------------------------------------------------
# 1. tiny 对拍
# ---------------------------------------------------------------------------
def _build_tiny_reference(tiny: GemmaConfig):
    """把 lerobot 的 π0 缩到 tiny。

    lerobot 的 `PaliGemmaWithExpertModel.__init__` 里写死了 vocab=257152、
    vision 的 intermediate_size=4304 / projection_dim=2048，而且 `CONFIG_MAPPING` 是懒加载的，
    直接改映射改不动。所以这里用它的 `PI0Pytorch`/`forward`/`sample_actions`，只把
    "按真实尺寸搭骨架"的那一步换成小尺寸（骨架仍然是 lerobot/transformers 的类）。
    """
    import lerobot.policies.pi0.modeling_pi0 as ref
    from torch import nn
    from transformers import GemmaConfig as TvGemma
    from transformers import PaliGemmaConfig
    from transformers import SiglipVisionConfig as TvSiglipVision

    vision_cfg = TvSiglipVision(
        hidden_size=TINY_VISION["hidden_size"],
        intermediate_size=TINY_VISION["intermediate_size"],
        num_hidden_layers=TINY_VISION["num_hidden_layers"],
        num_attention_heads=TINY_VISION["num_attention_heads"],
        image_size=IMAGE_SIZE,
        patch_size=14,
        projection_dim=TINY_VISION["projection_dim"],
        vision_use_head=False,  # 官方 ckpt 里没有 head.*，transformers 默认会建一个
    )
    text_cfg = TvGemma(
        hidden_size=tiny.width,
        intermediate_size=tiny.mlp_dim,
        num_hidden_layers=tiny.depth,
        num_attention_heads=tiny.num_heads,
        num_key_value_heads=tiny.num_kv_heads,
        head_dim=tiny.head_dim,
    )
    expert_cfg = TvGemma(
        hidden_size=tiny.width,
        intermediate_size=tiny.mlp_dim,
        num_hidden_layers=tiny.depth,
        num_attention_heads=tiny.num_heads,
        num_key_value_heads=tiny.num_kv_heads,
        head_dim=tiny.head_dim,
    )

    class _TinyPaliGemmaWithExpert(ref.PaliGemmaWithExpertModel):
        def __init__(self, vlm_config=None, action_expert_config=None, use_adarms=None, precision=torch.float32,
                     image_size=IMAGE_SIZE, freeze_vision_encoder=False, train_expert_only=False):
            nn.Module.__init__(self)
            self.freeze_vision_encoder = freeze_vision_encoder
            self.train_expert_only = train_expert_only
            # PaliGemmaConfig 会把 vision_config.projection_dim 强行改回 2048，这里再改回来
            pg_cfg = PaliGemmaConfig(vision_config=vision_cfg, text_config=text_cfg)
            pg_cfg.vision_config.projection_dim = TINY_VISION["projection_dim"]
            self.paligemma = ref.PaliGemmaForConditionalGenerationWithPiGemma(config=pg_cfg)
            # 官方 ckpt 只存 lm_head.weight，词嵌入与它共享（transformers 版不一定 tie，这里显式绑上）
            self.paligemma.model.language_model.embed_tokens.weight = self.paligemma.lm_head.weight
            self.gemma_expert = ref.PiGemmaForCausalLM(config=expert_cfg)
            self.gemma_expert.model.embed_tokens = None
            self.precision = precision
            self.to_bfloat16_for_selected_params(precision)
            self._set_requires_grad()

    ref.PaliGemmaWithExpertModel = _TinyPaliGemmaWithExpert
    ref.get_gemma_config = lambda variant: tiny

    # 守卫：确认最后真的只有 tiny 的层数
    probe = PaliGemmaConfig(vision_config=vision_cfg, text_config=text_cfg)
    assert probe.vision_config.num_hidden_layers == TINY_VISION["num_hidden_layers"]
    assert probe.text_config.hidden_size == tiny.width
    return ref


def run_tiny(device: str = "cuda", seed: int = 0) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    tiny = _tiny_gemma()
    vision = _tiny_vision()

    print("\n" + "=" * 78)
    print(f"1) tiny 对拍：本实现 vs lerobot PI0Pytorch（device={device}）")
    print("=" * 78)

    my_cfg = _tiny_pi0_config()
    torch.manual_seed(seed)
    mine = PI0(my_cfg, vlm_config=tiny, expert_config=tiny, vision_config=vision).to(device)

    ref_mod = _build_tiny_reference(tiny)
    ref_cfg = ref_mod.PI0Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype=torch.float32,
        device=device,
        chunk_size=my_cfg.chunk_size,
        n_action_steps=my_cfg.n_action_steps,
        max_state_dim=my_cfg.max_state_dim,
        max_action_dim=my_cfg.max_action_dim,
        num_inference_steps=my_cfg.num_inference_steps,
        image_resolution=(IMAGE_SIZE, IMAGE_SIZE),
    )
    ref = ref_mod.PI0Pytorch(ref_cfg).to(device)
    for sub in (
        ref.paligemma_with_expert.paligemma.model.language_model,
        ref.paligemma_with_expert.gemma_expert.model,
    ):
        sub.config._attn_implementation = "eager"

    n_params = sum(p.numel() for p in ref.parameters())
    if n_params > MAX_REF_PARAMS:
        raise SystemExit(f"reference model too large ({n_params:,} params) - 尺寸补丁未生效，已中止")
    print(f"  参数量 mine={sum(p.numel() for p in mine.parameters()):,}  ref={n_params:,}")

    report = mine.load_state_dict(ref.state_dict(), strict=False)
    missing = [k for k in report.missing_keys if "embed_tokens" not in k]
    if missing or report.unexpected_keys:
        raise AssertionError(f"weight transfer failed: missing={missing[:4]} unexpected={report.unexpected_keys[:4]}")
    mine.eval()
    ref.eval()

    # ---------------- 输入 ----------------
    g = torch.Generator().manual_seed(7)
    bsize, n_cam, lang_len = 2, 2, 6
    images = [(torch.rand(bsize, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g) * 2 - 1).to(device) for _ in range(n_cam)]
    img_masks = [torch.ones(bsize, dtype=torch.bool, device=device) for _ in range(n_cam)]
    img_masks[1][1] = False  # 一路空相机，顺带验证 mask
    lang_tokens = torch.randint(0, TINY["vocab_size"], (bsize, lang_len), generator=g).to(device)
    lang_masks = torch.ones(bsize, lang_len, dtype=torch.bool, device=device)
    lang_masks[0, -2:] = False
    state = torch.randn(bsize, my_cfg.max_state_dim, generator=g).to(device)
    actions = torch.randn(bsize, my_cfg.chunk_size, my_cfg.max_action_dim, generator=g).to(device)
    noise = torch.randn(bsize, my_cfg.chunk_size, my_cfg.max_action_dim, generator=g).to(device)
    time = torch.tensor([0.3, 0.8], device=device)

    with torch.no_grad():
        p_mine = mine.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        p_ref = ref.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        _compare("embed_prefix.embs", p_mine[0], p_ref[0], IMG_TOL)
        _compare("embed_prefix.pad_masks", p_mine[1].float(), p_ref[1].float())
        _compare("embed_prefix.att_masks", p_mine[2].bool().float(), p_ref[2].bool().float())

        s_mine = mine.embed_suffix(state, actions, time)
        s_ref = ref.embed_suffix(state, actions, time)
        _compare("embed_suffix.embs", s_mine[0], s_ref[0], IMG_TOL)
        _compare("embed_suffix.pad_masks", s_mine[1].float(), s_ref[1].float())

        loss_mine = mine.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        loss_ref = ref.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        _compare("loss(u_t - v_t)", loss_mine, loss_ref, IMG_TOL)
        print(f"  [INFO] loss={loss_mine.mean().item():.6f}")

        act_mine = mine.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone())
        act_ref = ref.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone())
        _compare("sample_actions", act_mine, act_ref, IMG_TOL)

    # ---------------- 纯文本塔：不含图像，应当逐位相同 ----------------
    with torch.no_grad():
        lang_emb = mine.paligemma_with_expert.embed_language_tokens(lang_tokens)
        pad = torch.ones(bsize, lang_len, dtype=torch.bool, device=device)
        att = torch.ones(bsize, lang_len, dtype=torch.bool, device=device)
        mask2d = make_att_2d_masks(pad, att)
        mask4d = prepare_attention_masks_4d(mask2d)
        pos = torch.cumsum(pad, dim=1) - 1
        out_mine = mine.paligemma_with_expert.paligemma.model.language_model(
            inputs_embeds=lang_emb, attention_mask=mask4d, position_ids=pos
        )
        out_ref = ref.paligemma_with_expert.paligemma.model.language_model(
            inputs_embeds=lang_emb, attention_mask=mask4d, position_ids=pos, use_cache=False
        ).last_hidden_state
    _compare("text tower (no image)", out_mine, out_ref, 0.0)

    # ---------------- 策略层：图像预处理 + 动作队列 ----------------
    policy = PI0Policy(my_cfg, vlm_config=tiny, expert_config=tiny, vision_config=vision).to(device)
    policy.model.load_state_dict(ref.state_dict(), strict=False)
    policy.config.input_features = {
        f"observation.images.cam{i}": {"type": "VISUAL", "shape": [3, IMAGE_SIZE, IMAGE_SIZE]} for i in range(n_cam)
    }
    policy.eval()
    batch = {
        "observation.state": state,
        **{f"observation.images.cam{i}": (images[i] + 1) / 2 for i in range(n_cam)},  # [0,1] 输入
        "observation.language.tokens": lang_tokens,
        "observation.language.attention_mask": lang_masks,
    }
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch)
        a0 = policy.select_action(dict(batch))
        policy.select_action(dict(batch))  # 第二次从队列取，不再前向
    print(f"  [OK ] predict_action_chunk: {tuple(chunk.shape)}   select_action: {tuple(a0.shape)}")
    _compare(
        "queue 剩余动作数",
        torch.tensor([float(len(policy._action_queue))]),
        torch.tensor([float(my_cfg.n_action_steps - 2)]),
    )

    del mine, ref, policy
    if device == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. 真实 ckpt 结构校验（只读 header）
# ---------------------------------------------------------------------------
def _curl_range(url: str, start: int, end: int, timeout: int = 300, retries: int = 4) -> bytes:
    """带重试的 HTTP Range 下载（本地代理偶发 SSL 35，重试即可）。"""
    for attempt in range(retries):
        proc = subprocess.run(
            ["curl", "-sL", "--retry", "3", "--max-time", str(timeout), "-r", f"{start}-{end}", url],
            check=False,
            capture_output=True,
        )
        if proc.returncode == 0 and len(proc.stdout) == end - start + 1:
            return proc.stdout
        print(f"    retry {attempt + 1}/{retries}: curl rc={proc.returncode} got={len(proc.stdout)}", flush=True)
    raise RuntimeError(f"failed to fetch bytes {start}-{end} of {url}")


def fetch_header(url: str = HF_URL, max_bytes: int = 4_000_000) -> tuple[dict[str, dict], int]:
    raw = _curl_range(url, 0, max_bytes, timeout=120)
    if len(raw) < 8:
        raise RuntimeError("failed to fetch safetensors header (empty response)")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len + 8 > len(raw):
        raise RuntimeError(f"header too large for the fetched range ({header_len} bytes)")
    header = json.loads(raw[8 : 8 + header_len].decode())
    header.pop("__metadata__", None)
    return header, 8 + header_len  # (header, 权重数据区起点)


def run_structure() -> None:
    print("\n" + "=" * 78)
    print(f"2) 真实 ckpt（{HF_REPO}）结构校验：只读 header，不下载权重")
    print("=" * 78)

    header, _base = fetch_header()
    ckpt = {k: tuple(v["shape"]) for k, v in header.items()}
    print(f"  ckpt tensors: {len(ckpt)}")

    with torch.device("meta"):
        model = PI0(PI0Config())
    mine = {k: tuple(v.shape) for k, v in model.state_dict().items()}

    tied = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    mine_cmp = {k: v for k, v in mine.items() if k != tied}

    missing = sorted(set(ckpt) - set(mine_cmp))
    extra = sorted(set(mine_cmp) - set(ckpt))
    shape_bad = {k: (mine_cmp[k], ckpt[k]) for k in ckpt if k in mine_cmp and mine_cmp[k] != ckpt[k]}

    ok = not missing and not extra and not shape_bad
    print(
        f"  [{'OK ' if ok else 'BAD'}] 键集与形状：ckpt={len(ckpt)} model={len(mine_cmp)} "
        f"missing={len(missing)} extra={len(extra)} shape_mismatch={len(shape_bad)}"
    )
    if not ok:
        print("   missing:", missing[:5])
        print("   extra:", extra[:5])
        print("   shape:", list(shape_bad.items())[:5])
        raise AssertionError("structure mismatch")

    n_params = 0
    for info in header.values():
        n = 1
        for d in info["shape"]:
            n *= d
        n_params += n
    print(
        f"  [OK ] 参数量（按 ckpt 统计）: {n_params:,}  约 {n_params * 4 / 1e9:.2f} GB (fp32)，"
        f"{n_params * 2 / 1e9:.2f} GB (bf16)"
    )
    print(f"  [OK ] 共享权重：{tied} 与 paligemma.lm_head.weight 同一条参数（ckpt 只存后者）")


# ---------------------------------------------------------------------------
# 3. 真实权重抽查：按偏移只取几个张量
# ---------------------------------------------------------------------------
def fetch_tensor(header: dict[str, dict], base: int, key: str, url: str = HF_URL) -> torch.Tensor:
    info = header[key]
    start, end = info["data_offsets"]
    raw = _curl_range(url, base + start, base + end - 1)
    dtype = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}[info["dtype"]]
    return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(info["shape"]).clone()


def run_spot(keys: list[str] | None = None) -> None:
    print("\n" + "=" * 78)
    print("3) 真实权重抽查：按字节偏移下载少量张量，assign 进 meta 模型")
    print("=" * 78)

    header, base = fetch_header()
    default_keys = [
        "state_proj.weight",
        "action_in_proj.bias",
        "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias",
        "paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
    ]
    keys = keys or [k for k in default_keys if k in header]

    with torch.device("meta"):
        model = PI0(PI0Config())

    for key in keys:
        tensor = fetch_tensor(header, base, key)
        model.load_state_dict({key: tensor}, strict=False, assign=True)
        module_path, _, leaf = key.rpartition(".")
        holder = model
        for part in module_path.split("."):
            holder = getattr(holder, part)
        loaded = getattr(holder, leaf)
        same = tuple(loaded.shape) == tuple(tensor.shape) and torch.equal(loaded, tensor)
        print(
            f"  [{'OK ' if same else 'BAD'}] {key:<70} {tuple(tensor.shape)} "
            f"mean={tensor.float().mean():+.4f} std={tensor.float().std():.4f}"
        )
        if not same:
            raise AssertionError(f"{key}: loaded tensor differs from ckpt bytes")

    print("  [OK ] 抽查张量全部落到正确模块且数值一致（命名/形状映射正确）")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiny", action="store_true", help="tiny 数值对拍")
    parser.add_argument("--structure", action="store_true", help="真实 ckpt 结构校验")
    parser.add_argument("--spot", action="store_true", help="真实权重抽查")
    parser.add_argument("--all", action="store_true", help="三层全跑")
    parser.add_argument("--device", default="cuda", help="tiny 对拍用的设备（cuda/cpu）")
    args = parser.parse_args()

    run_any = args.structure or args.spot or args.all
    if args.all or not run_any:
        run_tiny(args.device)
    if args.all or args.structure:
        run_structure()
    if args.all or args.spot:
        run_spot()

    print("\n全部校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
