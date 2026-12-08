"""Configuration and weight loading for the local policy implementations."""

import json
from dataclasses import fields
from pathlib import Path


def feature_config(cls, path):
    """Read old published LeRobot configs with the current typed feature schema."""
    import draccus

    raw = json.loads(Path(path).read_text())
    names = {item.name for item in fields(cls)}
    return draccus.decode(
        cls, {k: v for k, v in dict(raw, device="cpu").items() if k in names}
    )


MODELS = (
    "PI05",
    "OpenVLA",
    "SmolVLA",
    "CtrlWorld",
    "DreamDojo",
    "DreamZero",
    "FastWAM",
    "LingBotVLA",
    "DiT4DiT",
    "Motus",
    "VLAJEPA",
    "VPP2",
    "AW0",
    "PrismWAM",
    "SLA",
    "XiaomiR0",
    "InternW0Delta",
    "OpenWAMAlpha",
    "VFlash",
)
PI_HEAD = "model.paligemma_with_expert.paligemma.lm_head.weight"
PI_EMBED = (
    "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
)


def release(name):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}. Choices: {MODELS}")
    return json.loads((Path(__file__).parent / name / "release.json").read_text())


def build_model(name, **kwargs):
    from importlib import import_module

    if name not in MODELS:
        raise ValueError(f"Unknown model {name}")
    if name == "VFlash":
        raise ValueError(
            "VFlash requires a target and a bound drafter. Use load_policy with draft_dir."
        )
    builder = import_module(f"policy.{name}.checkpoint").build
    if name != "SLA" and str(kwargs.get("device")) == "meta":
        import torch

        with torch.device("meta"):
            return builder(**kwargs)
    return builder(**kwargs)


def canonical_key(name, key):
    return "model." + key if name == "PI05" and not key.startswith("model.") else key


def release_state(name, model):
    """Only tensors owned by this release, preserving paths into the full model."""
    if name == "AW0":
        return model._trainable_state_dict()
    if name in {"InternW0Delta", "PrismWAM", "VPP2"}:
        state = {}
        for prefix in release(name)["groups"].values():
            module = getattr(model, prefix, None)
            if module is None:
                continue
            weights = (
                module.adapter_state_dict()
                if prefix == "understanding"
                else module.state_dict()
            )
            state.update({f"{prefix}.{k}": v for k, v in weights.items()})
        return state
    return model.state_dict()


def grouped_tensors(state, groups):
    """Flatten native checkpoint groups while retaining the release's key names."""
    if not groups:
        return state
    result = {}
    for group, prefix in groups.items():
        for key, value in state.get(group, {}).items():
            dest = f"{prefix}.{key}" if prefix else key
            if dest in result:
                raise ValueError(f"Duplicate checkpoint tensor {dest}")
            result[dest] = value
    return result


TIED_WEIGHTS = {
    "PI05": {PI_HEAD: PI_EMBED},
    "XiaomiR0": {"vlm.model.language_model.embed_tokens.weight": "vlm.lm_head.weight"},
}


def load_policy(name, directory, device="cpu", **kwargs):
    """Load local files for the pinned release, with strict key and shape validation.

    DreamDojo expects its model/ DCP directory. For FastWAM provide the base Wan
    assets, and for DiT4DiT pass cosmos_path. Construct on a machine with enough RAM.
    """
    import torch
    from safetensors import safe_open

    info = release(name)
    directory = Path(directory)
    if name in {"VFlash", "SLA"}:
        from importlib import import_module

        return import_module(f"policy.{name}.checkpoint").load(
            directory, device=device, **kwargs
        )
    if name == "PrismWAM":
        kwargs.setdefault("asset_dir", directory / "libero")
    if name == "OpenWAMAlpha":
        kwargs.setdefault("asset_dir", directory)
    required_files = [".metadata"] if name == "DreamDojo" else info["files"]
    for filename in required_files:
        if not (directory / filename).is_file():
            raise FileNotFoundError(directory / filename)
    if (
        name in {"PI05", "OpenVLA", "SmolVLA", "XiaomiR0", "VLAJEPA", "Motus"}
        and (directory / "config.json").is_file()
    ):
        kwargs.setdefault("config", directory / "config.json")
    model = build_model(name, device=device, **kwargs)
    if name == "DreamDojo":
        import torch.distributed.checkpoint as dcp

        state = {"net_ema": model.state_dict()}
        dcp.load(state, checkpoint_id=directory, no_dist=True)
        model.load_state_dict(state["net_ema"], strict=True)
    elif info.get("groups"):
        targets = release_state(name, model)
        seen = set()
        for filename in info["files"]:
            state = torch.load(
                directory / filename, map_location="cpu", weights_only=True, mmap=True
            )
            for key, tensor in grouped_tensors(state, info["groups"]).items():
                if (
                    key in seen
                    or key not in targets
                    or tensor.shape != targets[key].shape
                ):
                    raise ValueError(
                        f"Unexpected, duplicate or misshaped {key} in {filename}"
                    )
                targets[key].copy_(tensor)
                seen.add(key)
            del state
        if missing := targets.keys() - seen:
            raise ValueError(
                f"Checkpoint missing {len(missing)} tensors: {sorted(missing)[:5]}"
            )
    elif info["files"][0].endswith(".pt"):
        state = torch.load(
            directory / info["files"][0],
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if name == "FastWAM":
            model.mot.load_state_dict(state["mot"], strict=True)
            model.proprio_encoder.load_state_dict(state["proprio_encoder"], strict=True)
        else:
            model.load_state_dict(state, strict=True)
    else:
        targets = model.state_dict()
        seen = set()
        with torch.no_grad():
            for filename in info["files"]:
                with safe_open(
                    directory / filename, framework="pt", device="cpu"
                ) as handle:
                    for key in handle.keys():  # noqa: SIM118 - safe_open exposes keys(), not iteration.
                        dest = canonical_key(name, key)
                        if dest not in targets or dest in seen:
                            raise ValueError(
                                f"Unexpected or duplicate checkpoint tensor {key}"
                            )
                        tensor = handle.get_tensor(key)
                        if tensor.shape != targets[dest].shape:
                            raise ValueError(
                                f"{key}: {tuple(tensor.shape)} != {tuple(targets[dest].shape)}"
                            )
                        targets[dest].copy_(tensor)
                        seen.add(dest)
                        if tied := TIED_WEIGHTS.get(name, {}).get(dest):
                            targets[tied].copy_(tensor)
                            seen.add(tied)
        missing = targets.keys() - seen
        if missing:
            raise ValueError(
                f"Checkpoint missing {len(missing)} tensors: {sorted(missing)[:5]}"
            )
    if name == "DreamZero":
        model.action_head._device = str(device)
    if name in {"LingBotVLA", "DreamZero"}:
        model.to(dtype=torch.bfloat16)
    return model.to(device).eval()
