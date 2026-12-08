"""Single-device GR1 teacher rollout in normalized Wan latent space."""

import torch
from .scheduler import FlowUniPCMultistepScheduler


@torch.inference_mode()
def predict_latents(net, first_frame, actions, context, noise, steps=35, shift=5):
    """Use the released guidance=0 evaluation path.

    first_frame [B,16,1,H,W], noise [B,16,T,H,W], actions [B,(T-1)*4,384],
    context [B,L,100352]. Cameras, action features and text embeddings follow GR1 training.
    """
    batch, _, frames, height, width = noise.shape
    if first_frame.shape != noise[:, :, :1].shape:
        raise ValueError("first_frame must contain one conditioning latent per example")
    if actions.shape[:2] != (batch, (frames - 1) * net._num_action_per_latent_frame):
        raise ValueError("Action count must match the number of future latent frames")
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
    )
    scheduler.set_timesteps(steps, device=noise.device, shift=shift)
    mask = noise.new_zeros(batch, 1, frames, height, width)
    mask[:, :, :1] = 1
    pad = noise.new_zeros(batch, 1, height, width)
    dtype = next(net.parameters()).dtype
    sample = noise.float()
    for t in scheduler.timesteps:
        x = torch.cat((first_frame, sample[:, :, 1:]), dim=2).to(dtype)
        velocity = net(
            x,
            t.reshape(1, 1).expand(batch, 1),
            context.to(dtype),
            condition_video_input_mask_B_C_T_H_W=mask,
            padding_mask=pad,
            action=actions.to(dtype),
        ).float()
        velocity[:, :, :1] = noise[:, :, :1] - first_frame
        sample = scheduler.step(velocity, t, sample, return_dict=False)[0]
    return sample
