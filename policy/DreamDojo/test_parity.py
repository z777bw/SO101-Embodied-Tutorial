"""Compare the GR1 action-conditioning path on a shared tiny Cosmos backbone."""

import argparse
import ast
from pathlib import Path
import torch

from . import action_dit
from .rollout import predict_latents


def compare(checkout):
    # Execute just the two upstream network definitions. Their base is the local
    # single-device Cosmos DiT, so this test isolates action and time conditioning.
    source = (
        Path(checkout)
        / "cosmos_predict2/_src/predict2/action/networks/action_conditioned_minimal_v1_lvg_dit.py"
    )
    tree = ast.parse(source.read_text())
    tree.body = [
        entry
        for entry in tree.body
        if isinstance(entry, ast.ClassDef)
        and entry.name in {"Mlp", "ActionChunkConditionedMinimalV1LVGDiT"}
    ]
    namespace = vars(action_dit).copy()
    exec(compile(tree, str(source), "exec"), namespace)
    cfg = dict(
        max_img_h=8,
        max_img_w=8,
        max_frames=8,
        in_channels=4,
        out_channels=4,
        patch_spatial=2,
        patch_temporal=1,
        model_channels=32,
        num_blocks=2,
        num_heads=2,
        pos_emb_cls="rope3d",
        use_adaln_lora=True,
        adaln_lora_dim=8,
        crossattn_emb_channels=16,
        action_dim=6,
        num_action_per_chunk=8,
        temporal_compression_ratio=4,
        rope_enable_fps_modulation=False,
    )
    torch.manual_seed(82)
    left = action_dit.ActionChunkConditionedMinimalV1LVGDiT(**cfg).eval()
    right = namespace["ActionChunkConditionedMinimalV1LVGDiT"](**cfg).eval()
    # The upstream initialization zeroes the final projection. Use nonzero weights
    # so that this test actually measures a dependence on the actions.
    torch.nn.init.normal_(left.final_layer.linear.weight, std=0.02)
    right.load_state_dict(left.state_dict(), strict=True)
    noise, initial = torch.randn(1, 4, 3, 8, 8), torch.randn(1, 4, 1, 8, 8)
    actions, context = torch.randn(1, 8, 6), torch.randn(1, 2, 16)

    def check_condition_frame(_net, inputs):
        torch.testing.assert_close(inputs[0][:, :, :1], initial)

    hook = left.register_forward_pre_hook(check_condition_frame)
    a = predict_latents(left, initial, actions, context, noise, steps=2)
    b = predict_latents(right, initial, actions, context, noise, steps=2)
    torch.testing.assert_close(a, b)
    hook.remove()
    changed = predict_latents(left, initial, -actions, context, noise, steps=2)
    assert not torch.allclose(a[:, :, 1:], changed[:, :, 1:])
    print(
        f"Conditioned rollout {tuple(a.shape)}, max absolute error {(a - b).abs().max().item():.3g}"
    )


def compare_vae(checkout):
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange
    from policy.DreamZero.modules.wan_video_vae import VideoVAE_

    source = Path(checkout) / "cosmos_predict2/_src/predict2/tokenizers/wan2pt1.py"
    tree = ast.parse(source.read_text())
    # The model classes have no distributed dependencies. Only the upstream
    # file loader and parallel inference wrapper require Megatron.
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name not in {"WanVAE", "Wan2pt1VAEInterface"}
        or isinstance(node, ast.FunctionDef)
        and node.name == "count_conv3d"
    ]
    namespace = dict(torch=torch, nn=nn, F=F, rearrange=rearrange, CACHE_T=2)
    exec(compile(tree, str(source), "exec"), namespace)
    cfg = dict(
        dim=8,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
    )
    local, upstream = VideoVAE_(**cfg).eval(), namespace["WanVAE_"](**cfg).eval()
    upstream.load_state_dict(local.state_dict(), strict=True)
    scale = [torch.rand(4), torch.rand(4)]
    image, latent = torch.randn(1, 3, 1, 32, 32), torch.randn(1, 4, 4, 4, 4)
    torch.testing.assert_close(
        local.encode(image, scale), upstream.encode(image, scale)
    )
    torch.testing.assert_close(
        local.decode(latent, scale), upstream.decode(latent, scale)
    )
    print("Wan VAE: one-frame encoding and 13-frame decoding match upstream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout")
    with torch.inference_mode():
        checkout = parser.parse_args().checkout
        compare(checkout)
        compare_vae(checkout)
