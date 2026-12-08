"""Small comparisons against an independent checkout of the cited source.

Example: python -m policy.test_source_parity FastWAM /path/to/FastWAM
Run with each model's documented dependency versions. DreamZero uses CUDA.
"""

import argparse
from functools import partial
from importlib import import_module
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn


def compare(left, right, *args, **kwargs):
    right.load_state_dict(left.state_dict(), strict=True)
    left.eval()
    right.eval()
    torch.manual_seed(17)
    actual = left(*args, **kwargs)
    torch.manual_seed(17)
    expected = right(*args, **kwargs)
    if hasattr(actual, "sample"):
        actual, expected = actual.sample, expected.sample
    torch.testing.assert_close(actual, expected)
    print(
        f"{tuple(actual.shape)} max absolute error {(actual - expected).abs().max().item():.3g}"
    )


def ctrl_world(root):
    from policy.CtrlWorld.unet_spatio_temporal_condition import (
        UNetSpatioTemporalConditionModel,
    )

    sys.path.insert(0, str(root / "models"))
    upstream = import_module(
        "unet_spatio_temporal_condition"
    ).UNetSpatioTemporalConditionModel
    cfg = dict(
        block_out_channels=(32,),
        down_block_types=("CrossAttnDownBlockSpatioTemporal",),
        up_block_types=("CrossAttnUpBlockSpatioTemporal",),
        layers_per_block=1,
        num_attention_heads=(4,),
        cross_attention_dim=16,
        addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=24,
    )
    compare(
        UNetSpatioTemporalConditionModel(**cfg),
        upstream(**cfg),
        torch.randn(1, 3, 8, 8, 8),
        torch.tensor([1.0]),
        encoder_hidden_states=torch.randn(1, 3, 16),
        added_time_ids=torch.tensor([[7.0, 127.0, 0.0]]),
        frame_level_cond=True,
    )

    from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler
    from types import SimpleNamespace
    from transformers import (
        CLIPImageProcessor,
        CLIPVisionConfig,
        CLIPVisionModelWithProjection,
    )
    from policy.CtrlWorld.ctrl_world import CrtlWorld
    from policy.CtrlWorld.pipeline_ctrl_world import CtrlWorldDiffusionPipeline

    # The released action encoder returns 1024 conditioning channels at each frame.
    cfg["cross_attention_dim"] = 1024
    vae = AutoencoderKLTemporalDecoder(
        block_out_channels=(32,) * 4, down_block_types=("DownEncoderBlock2D",) * 4
    )
    pipe = CtrlWorldDiffusionPipeline(
        vae,
        CLIPVisionModelWithProjection(
            CLIPVisionConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
            )
        ),
        UNetSpatioTemporalConditionModel(**cfg),
        EulerDiscreteScheduler(),
        CLIPImageProcessor(),
    )
    args = SimpleNamespace(
        action_dim=7,
        num_history=6,
        num_frames=5,
        text_cond=False,
        fps=7,
        motion_bucket_id=127,
    )
    rollout = (
        CrtlWorld(args, pipe, nn.Identity(), None)
        .eval()
        .predict_latents(
            torch.randn(1, 4, 8, 8),
            torch.randn(1, 6, 4, 8, 8),
            torch.randn(1, 11, 7),
            steps=2,
        )
    )
    assert rollout.shape == (1, 5, 4, 8, 8) and torch.isfinite(rollout).all()
    print(f"Conditioned rollout {tuple(rollout.shape)}")


def fastwam(root):
    from policy.FastWAM import fastwam as local
    from policy.FastWAM.wan_video_dit import WanVideoDiT

    sys.path.insert(0, str(root / "src"))
    upstream = import_module("fastwam.models.wan22.fastwam")
    ref_video = import_module("fastwam.models.wan22.wan_video_dit").WanVideoDiT
    common = dict(
        hidden_dim=32,
        ffn_dim=64,
        freq_dim=16,
        text_dim=24,
        num_heads=2,
        attn_head_dim=24,
        num_layers=2,
        eps=1e-6,
    )

    def build(module, video_cls):
        video = video_cls(
            **common,
            has_image_input=False,
            patch_size=(1, 2, 2),
            in_dim=4,
            out_dim=4,
            seperated_timestep=True,
            video_attention_mask_mode="first_frame_causal",
        )
        action = module.ActionDiT(**common, action_dim=6)
        mot = module.MoT({"video": video, "action": action})
        return module.FastWAM(video, action, mot, nn.Identity(), text_dim=24).eval()

    left, right = build(local, WanVideoDiT), build(upstream, ref_video)
    right.load_state_dict(left.state_dict(), strict=True)
    args = (
        torch.randn(1, 4, 1, 8, 8),
        torch.randn(1, 4, 6),
        torch.tensor([400.0]),
        torch.randn(1, 5, 24),
        torch.ones(1, 5, dtype=torch.bool),
        True,
    )
    a, b = left._predict_action_noise(*args), right._predict_action_noise(*args)
    torch.testing.assert_close(a, b)
    print(
        f"MoT action velocity {tuple(a.shape)}, max absolute error {(a - b).abs().max().item():.3g}"
    )


def dit4dit(root):
    from omegaconf import OmegaConf
    from policy.DiT4DiT import ActionDiT as local
    from policy.DiT4DiT.checkpoint import CONFIG

    sys.path.insert(0, str(root))
    upstream = import_module("DiT4DiT.model.modules.action_model.ActionDiT")
    config = OmegaConf.load(CONFIG)
    cfg = config.framework.action_model
    cfg.hidden_size = 32
    cfg.diffusion_model_cfg.update(
        dict(num_layers=2, cross_attention_dim=16, output_dim=32)
    )
    tiny = dict(input_embedding_dim=32, num_attention_heads=4, attention_head_dim=8)
    with (
        patch.dict(local.DiTConfig, {"DiT-B": tiny}),
        patch.dict(upstream.DiTConfig, {"DiT-B": tiny}),
    ):
        left = local.FlowmatchingActionHead(config).eval()
        right = upstream.FlowmatchingActionHead(config).eval()
    right.load_state_dict(left.state_dict(), strict=True)
    context, state = torch.randn(1, 5, 16), torch.randn(1, 1, cfg.state_dim)
    torch.manual_seed(22)
    a = left.predict_action(context, state)
    torch.manual_seed(22)
    b = right.predict_action(context, state)
    torch.testing.assert_close(a, b)
    print(
        f"Cosmos-conditioned action sample {tuple(a.shape)}, max absolute error {(a - b).abs().max().item():.3g}"
    )


def dreamzero(root):
    from policy.DreamZero.modules import wan_video_dit_action_casual_chunk as local

    sys.path.insert(0, str(root))
    upstream = import_module(
        "groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk"
    )
    args = (torch.randn(2, 4, 6), torch.rand(2, 4), torch.tensor([0, 1]))
    compare(
        local.MultiEmbodimentActionEncoder(6, 32, 2),
        upstream.MultiEmbodimentActionEncoder(6, 32, 2),
        *args,
    )
    cfg = dict(
        model_type="i2v",
        frame_seqlen=4,
        text_len=5,
        in_dim=8,
        dim=48,
        ffn_dim=64,
        freq_dim=16,
        text_dim=24,
        out_dim=4,
        num_heads=2,
        num_layers=2,
        max_chunk_size=3,
        action_dim=6,
        max_state_dim=8,
        hidden_size=32,
        num_action_per_block=4,
        num_state_per_block=1,
    )
    import os

    with patch.dict(os.environ, {"ATTENTION_BACKEND": "torch"}):
        left, right = local.CausalWanModel(**cfg), upstream.CausalWanModel(**cfg)
    # The released network learns this projection, which starts at zero.
    left, right = left.cuda(), right.cuda()
    nn.init.normal_(left.head.head.weight, std=0.02)
    right.load_state_dict(left.state_dict(), strict=True)
    inputs = dict(
        x=torch.randn(1, 4, 1, 4, 4),
        timestep=torch.tensor([[500.0]]),
        context=torch.randn(1, 5, 24),
        seq_len=4,
        crossattn_cache=[],
        current_start_frame=1,
        timestep_action=torch.full((1, 4), 500.0),
        action=torch.randn(1, 4, 6),
        state=torch.randn(1, 1, 8),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )
    inputs.update(
        y=torch.randn_like(inputs["x"]), clip_feature=torch.randn(1, 257, 1280)
    )
    inputs = {
        k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
    }
    cache = [torch.randn(2, 1, 4, 2, 24, device="cuda") for _ in range(2)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = left.eval()(**inputs, kv_cache=[c.clone() for c in cache])
        b = right.eval()(**inputs, kv_cache=[c.clone() for c in cache])
    torch.testing.assert_close(a, b)
    print(
        f"Cached video and action velocities {tuple(a[0].shape)}, {tuple(a[1].shape)} match upstream"
    )


def openvla(root):
    from timm.models.vision_transformer import VisionTransformer
    from policy.OpenVLA import modeling_prismatic as local
    from policy.OpenVLA.checkpoint import CONFIG

    # Use the official standalone HF files without importing its training package.
    sys.path.insert(0, str(root / "prismatic/extern"))
    upstream = import_module("hf.modeling_prismatic")

    def build(module):
        cfg = module.OpenVLAConfig.from_json_file(str(CONFIG))
        cfg.image_sizes = [28, 28]
        cfg.text_config.hidden_size = 32
        cfg.text_config.intermediate_size = 64
        cfg.text_config.num_hidden_layers = 2
        cfg.text_config.num_attention_heads = cfg.text_config.num_key_value_heads = 4
        return module.OpenVLAForActionPrediction(cfg).eval()

    def vit(*args, **kwargs):
        return VisionTransformer(
            img_size=28,
            patch_size=14,
            embed_dim=32,
            depth=2,
            num_heads=4,
            num_classes=0,
        )

    with patch.object(local.timm, "create_model", vit):
        left, right = build(local), build(upstream)
    right.load_state_dict(left.state_dict(), strict=True)
    inputs = dict(
        input_ids=torch.tensor([[1, 17, 29871]]), pixel_values=torch.randn(1, 6, 28, 28)
    )
    a, b = left(**inputs).logits, right(**inputs).logits
    torch.testing.assert_close(a, b)
    key = next(iter(left.norm_stats))
    import numpy as np

    np.testing.assert_array_equal(
        left.predict_action(**inputs, unnorm_key=key, do_sample=False),
        right.predict_action(**inputs, unnorm_key=key, do_sample=False),
    )
    print(
        f"Vision + language logits {tuple(a.shape)}, max absolute error {(a - b).abs().max().item():.3g}; decoded actions match"
    )


# These releases use distinct implementations and import paths for the Wan block.
WAN_BLOCKS = {
    "VPP2": "vpp2.models.wan21_14b.wan_video_dit",
    "PrismWAM": "prismwam.models.wan22.wan_video_dit",
    "InternW0Delta": "wam.model.backbones.wan22.wan_video_dit",
    "AW0": "agenticwam.models.experts.wan_video_dit",
    "OpenWAMAlpha": "openwam.model.video_backbone.wan.models.dit",
}


def wan_dit_block(name, root):
    module = WAN_BLOCKS[name]
    sys.path.insert(0, str(root if name == "OpenWAMAlpha" else root / "src"))
    local = import_module(f"policy.{name}.{module}")
    upstream = import_module(module)
    config = {"hidden_dim": 32, "attn_head_dim": 8, "num_heads": 4, "ffn_dim": 64}
    context_tokens = 5
    if name == "VPP2":
        config.update(cross_attn_type="i2v", cross_attn_norm=True)
        context_tokens += 257  # CLIP image tokens precede the text.
    if name == "OpenWAMAlpha":
        config = {"has_image_input": False, "dim": 32, "num_heads": 4, "ffn_dim": 64}
    angles = torch.randn(4, 1, 4)
    context_mask = torch.ones(1, 4, context_tokens, dtype=torch.bool)
    context_mask[..., -1] = False
    compare(
        local.DiTBlock(**config),
        upstream.DiTBlock(**config),
        torch.randn(1, 4, 32),
        torch.randn(1, context_tokens, 32),
        torch.randn(1, 4, 6, 32),
        torch.polar(torch.ones_like(angles), angles),
        context_mask=context_mask,
        self_attn_mask=torch.ones(4, 4, dtype=torch.bool).tril(),
    )


def vla_jepa(root):
    from policy.VLAJEPA.action_head import VLAJEPAActionHead
    from policy.VLAJEPA.configuration_vla_jepa import VLAJEPAConfig

    sys.path.insert(0, str(root / "src"))
    upstream = import_module("lerobot.policies.vla_jepa.action_head").VLAJEPAActionHead
    cfg = VLAJEPAConfig(
        action_num_layers=2,
        action_num_heads=2,
        action_attention_head_dim=16,
        action_hidden_size=32,
        action_dim=6,
        chunk_size=4,
        n_action_steps=4,
        num_inference_timesteps=3,
        device="cpu",
    )
    left, right = VLAJEPAActionHead(cfg, 32), upstream(cfg, 32)
    inputs = torch.randn(1, 5, 32), torch.randn(1, cfg.state_dim)
    compare(left, right, inputs[0], torch.randn(1, 4, 6), inputs[1])
    torch.manual_seed(23)
    actual = left.predict_action(*inputs)
    torch.manual_seed(23)
    expected = right.predict_action(*inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print(f"VLA-JEPA: all {actual.numel()} sampled action values match")


def sla(root):
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from policy.SLA.openpi.models.projectors import AlignProjector

    sys.path.insert(0, str(root / "SLA" / "src"))
    upstream = import_module("openpi.models.projectors").AlignProjector
    cfg = SimpleNamespace(
        vggt_dim=4,
        vla_adapt_layers_align=False,
        vggt_adapt_layers_align=False,
        iSF_zscore=False,
        use_vlm_norm=True,
    )
    args = (
        jax.random.normal(jax.random.key(1), (1, 3, 8)),
        jax.random.normal(jax.random.key(2), (1, 3, 8)),
        jnp.array([[True, False, True]]),
    )
    local_loss = AlignProjector(8, cfg, nnx.Rngs(7))(*args)
    ref_loss = upstream(8, cfg, nnx.Rngs(7))(*args)
    assert jnp.isfinite(local_loss) and jnp.array_equal(local_loss, ref_loss)
    print(f"SLA: masked alignment loss matches upstream ({float(local_loss):.7g})")


TESTS = {
    "VLAJEPA": vla_jepa,
    "SLA": sla,
    **{name: partial(wan_dit_block, name) for name in WAN_BLOCKS},
    "OpenVLA": openvla,
    "CtrlWorld": ctrl_world,
    "DreamZero": dreamzero,
    "FastWAM": fastwam,
    "DiT4DiT": dit4dit,
}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=TESTS)
    p.add_argument("checkout", type=Path)
    args = p.parse_args()
    torch.manual_seed(12)
    with torch.inference_mode():
        TESTS[args.model](args.checkout.resolve())
