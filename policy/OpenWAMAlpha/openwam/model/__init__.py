# Import architecture packages to trigger @register_architecture decorators
from policy.OpenWAMAlpha.openwam.model import architectures  # noqa: F401
from policy.OpenWAMAlpha.openwam.model.action_backbone.separate_action_dit import ActionDiT, ActionDiTState
from policy.OpenWAMAlpha.openwam.model.action_backbone.shared_action_backbone import SharedMoEActionBackbone
from policy.OpenWAMAlpha.openwam.model.architectures import (
    ARCHITECTURE_METADATA,
    ARCHITECTURE_REGISTRY,
    ARCHITECTURE_SUPPORT,
    ActionState,
    BaseWAMArchitecture,
    CanonicalArchitectureSpec,
    build_architecture,
    get_architecture_support,
    list_supported_architectures,
    normalize_architecture_spec,
    resolve_architecture_config,
)

__all__ = [
    "ActionDiT",
    "ActionDiTState",
    "SharedMoEActionBackbone",
    "BaseWAMArchitecture",
    "ActionState",
    "ARCHITECTURE_METADATA",
    "ARCHITECTURE_REGISTRY",
    "ARCHITECTURE_SUPPORT",
    "build_architecture",
    "get_architecture_support",
    "list_supported_architectures",
    "normalize_architecture_spec",
    "resolve_architecture_config",
    "CanonicalArchitectureSpec",
]
