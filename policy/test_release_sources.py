"""Compare selected inference paths with pinned public source without importing a model.

Run from the repository root with python -m policy.test_release_sources.
"""

import argparse
import ast
from pathlib import Path
from urllib.request import urlopen

from .checkpoints import release

# The last definition is the active method if an upstream class redefines a method.
SOURCES = {
    "Motus": (
        "models/motus.py",
        "inference/robotwin/Motus/",
        ("Motus.inference_step",),
    ),
    "VLAJEPA": (
        "modeling_vla_jepa.py",
        "",
        ("VLAJEPAModel.predict_action", "VLAJEPAPolicy.predict_action_chunk"),
    ),
    "VPP2": ("vpp2/models/wan21_14b/vpp2.py", "src/", ("VPP2.infer_action",)),
    "AW0": (
        "agenticwam/models/cosmos_mot/agenticwam_model.py",
        "src/",
        ("AgenticWAMCosmos.infer_action_trimodal", "AgenticWAMCosmos.infer_action"),
    ),
    "PrismWAM": (
        "prismwam/models/wan22/rgb_depth_action.py",
        "src/",
        (
            "PrismWAMRGBDepthAction.infer_action",
            "build_rgb_depth_action_attention_mask",
        ),
    ),
    "SLA": (
        "openpi/models/pi0_align.py",
        "SLA/src/",
        ("Pi0Align.compute_align_losses",),
    ),
    "XiaomiR0": (
        "modeling_mibot.py",
        "",
        ("MiBoTForActionGeneration.forward", "MiBoTForActionGeneration.dit_forward"),
    ),
    "InternW0Delta": (
        "wam/inference/online_action_policy.py",
        "src/",
        ("infer_online_action_chunk",),
    ),
    "OpenWAMAlpha": (
        "openwam/model/architectures/dual_system/joint_self_attn.py",
        "",
        ("DualSystemSelfAttnArchitecture.forward",),
    ),
    "VFlash": (
        "eaglevl/model/vflash/modeling_dflash.py",
        "Embodied/",
        ("DFlashDraftModel.forward",),
    ),
}


def body(source, name):
    node = ast.parse(source)
    for part in name.split("."):
        node = next(n for n in reversed(node.body) if getattr(n, "name", None) == part)
    return ast.dump(node)


def compare(name):
    file, prefix, methods = SOURCES[name]
    info = release(name)
    if name == "XiaomiR0":
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{file}"
    elif name == "VLAJEPA":
        url = (
            info["implementation"]
            .replace("github.com", "raw.githubusercontent.com")
            .replace("/tree/", "/")
            + "/"
            + file
        )
    else:
        url = (
            info["source"].replace("github.com", "raw.githubusercontent.com")
            + f"/{info['commit']}/{prefix}{file}"
        )
    with urlopen(url, timeout=40) as response:
        upstream = response.read(2 << 20).decode()
    local = (Path(__file__).parent / name / file).read_text()
    for method in methods:
        if body(local, method) != body(upstream, method):
            raise AssertionError(f"{name}: {method} differs from {url}")
    print(f"{name}: {', '.join(methods)} matches upstream", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SOURCES)
    args = parser.parse_args()
    for model in [args.model] if args.model else SOURCES:
        compare(model)
