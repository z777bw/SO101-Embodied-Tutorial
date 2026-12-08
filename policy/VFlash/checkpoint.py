from pathlib import Path


def load(directory, device="cuda", *, draft_dir, dtype=None):
    """Load a locally trained target/drafter pair and verify its upstream binding."""
    import torch
    from transformers import AutoTokenizer

    from .eaglevl.model.eagle_embodied.modeling_eagle_embodied import (
        EagleEmbodiedForConditionalGeneration,
    )

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model, info = EagleEmbodiedForConditionalGeneration.from_pretrained(
        directory,
        dtype=dtype or torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"VFlash target checkpoint mismatch: {info}")
    model.to(device).eval()
    model.load_vflash_draft(str(Path(draft_dir).resolve()), tokenizer=tokenizer)
    return model
