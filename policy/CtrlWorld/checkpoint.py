import json
from pathlib import Path
from types import SimpleNamespace

from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler
from transformers import (
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModelWithProjection,
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
)

from .ctrl_world import CrtlWorld
from .pipeline_ctrl_world import CtrlWorldDiffusionPipeline
from .unet_spatio_temporal_condition import UNetSpatioTemporalConditionModel

CONFIG = Path(__file__).resolve().parents[2] / "config/CtrlWorld"


def build(config=CONFIG, device="cpu", tokenizer=None):
    root = Path(config)
    svd = root / "svd"
    vision = CLIPVisionModelWithProjection(
        CLIPVisionConfig.from_pretrained(svd / "image_encoder")
    )
    text_config = CLIPTextConfig.from_pretrained(root / "clip")
    scheduler_cfg = json.loads((svd / "scheduler/scheduler_config.json").read_text())
    # Euler constructs a small host-side sigma schedule.
    import torch

    with torch.device("cpu"):
        scheduler = EulerDiscreteScheduler.from_config(scheduler_cfg)
    pipe = CtrlWorldDiffusionPipeline(
        vae=AutoencoderKLTemporalDecoder.from_config(
            json.loads((svd / "vae/config.json").read_text())
        ),
        unet=UNetSpatioTemporalConditionModel(),
        image_encoder=vision,
        scheduler=scheduler,
        feature_extractor=CLIPImageProcessor.from_pretrained(svd / "feature_extractor"),
    )
    args = SimpleNamespace(
        num_history=6,
        num_frames=5,
        action_dim=7,
        fps=7,
        motion_bucket_id=127,
        text_cond=True,
        frame_level_cond=True,
        his_cond_zero=False,
    )
    return CrtlWorld(args, pipe, CLIPTextModelWithProjection(text_config), tokenizer)
