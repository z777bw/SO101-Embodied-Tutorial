"""DreamDojo GR1 video rollout with the Wan 2.1 causal VAE."""

from pathlib import Path

import torch

from policy.DreamZero.modules.wan_video_vae import WanVideoVAE
from .rollout import predict_latents


def load_vae(path, device="cpu", dtype=torch.float32):
    """Load the original Wan2.1_VAE.pth, shared by the Wan and Cosmos models."""
    vae = WanVideoVAE()
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    vae.model.load_state_dict(state, strict=True)
    return vae.eval().to(device=device, dtype=dtype)


@torch.inference_mode()
def predict_video(net, vae, image, actions, context, *, steps=35, generator=None):
    """Predict [B,3,1+N,H,W] video in [-1,1] from one RGB frame and N GR1 actions.

    Image [B,3,H,W] uses [-1,1]. Use the released teacher's Wan scale (no
    extra dataset mean/std) and the evaluation text embedding for the embodiment.
    """
    if image.ndim != 4 or image.shape[1] != 3 or any(d % 8 for d in image.shape[-2:]):
        raise ValueError(
            "Expected [B,3,H,W] with spatial dimensions divisible by eight"
        )
    if actions.ndim != 3 or actions.shape[1] % net._num_action_per_latent_frame:
        raise ValueError("Expected a whole number of four-action latent steps")
    ref = next(net.parameters())
    vae_ref = next(vae.parameters())
    first = vae.encode(image.to(vae_ref).unsqueeze(2)).to(ref)
    frames = 1 + actions.shape[1] // net._num_action_per_latent_frame
    noise = torch.randn(
        (*first.shape[:2], frames, *first.shape[-2:]),
        device=ref.device,
        dtype=torch.float32,
        generator=generator,
    )
    latent = predict_latents(
        net, first, actions.to(ref), context.to(ref), noise, steps=steps
    )
    return vae.decode(latent.to(vae_ref))
