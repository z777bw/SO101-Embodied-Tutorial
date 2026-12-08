"""Exercise the target + draft loading path with tiny, deterministically bound CPU weights."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config

from policy.checkpoints import load_policy

from .eaglevl.model.eagle_embodied.configuration_eagle_embodied import (
    EagleEmbodiedConfig,
)
from .eaglevl.model.eagle_embodied.modeling_eagle_embodied import (
    EagleEmbodiedForConditionalGeneration,
)
from .eaglevl.model.vflash.binding import (
    build_vflash_draft_config,
    tokenizer_fingerprint,
)
from .eaglevl.model.vflash.modeling_dflash import (
    DFlashDraftModel,
    module_weight_fingerprint,
)


@torch.inference_mode()
def test_paired_load():
    torch.manual_seed(5)
    text = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=32,
        num_hidden_layers=10,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        architectures=["Qwen3ForCausalLM"],
        dtype="float32",
    )
    vision = {
        "model_type": "moonvit",
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "init_pos_emb_width": 4,
        "init_pos_emb_height": 4,
    }
    schema = {"mask_token_id": 1}
    cfg = EagleEmbodiedConfig(
        text_config=text, vision_config=vision, physical_atom_config=schema
    )
    target = EagleEmbodiedForConditionalGeneration(cfg).eval()
    vocab = {f"tok{i}": i for i in range(32)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="tok0"))
    )
    with TemporaryDirectory() as temp:
        root = Path(temp)
        target.save_pretrained(root / "target")
        tokenizer.save_pretrained(root / "target")
        draft_cfg = build_vflash_draft_config(
            text,
            mask_token_id=1,
            physical_atom_config=schema,
            target_model_id="tiny",
            target_weights_sha256=module_weight_fingerprint(target),
            target_tokenizer_sha256=tokenizer_fingerprint(tokenizer),
        )
        draft = DFlashDraftModel(draft_cfg).eval()
        draft.save_pretrained(root / "draft")
        restored = load_policy(
            "VFlash",
            root / "target",
            draft_dir=root / "draft",
            device="cpu",
            dtype=torch.float32,
        )
        noise = torch.randn(1, 3, 32, dtype=torch.float32)
        history = torch.randn(1, 2, 160, dtype=torch.float32)
        for name, value in draft.state_dict().items():
            torch.testing.assert_close(
                restored.vflash_draft.state_dict()[name], value, rtol=0, atol=0
            )
        # The published kernel uses its eager path for an explicit additive mask.
        mask = torch.zeros(1, 1, 3, 5, dtype=noise.dtype)
        expected = draft(noise, history, attention_mask=mask)
        actual = restored.vflash_draft(noise, history, attention_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.isfinite(actual).all()
        print(
            f"VFlash: reloaded bound Eagle target and five-layer drafter, identical {tuple(actual.shape)} output"
        )


if __name__ == "__main__":
    test_paired_load()
