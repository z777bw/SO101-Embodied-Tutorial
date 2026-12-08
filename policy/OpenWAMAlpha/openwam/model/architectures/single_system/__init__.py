"""SingleSystem architecture family.

- :class:`SingleSystemVanillaArchitecture` — vanilla single system.
- :class:`SingleSystemMoEArchitecture` — adds expert FFN at configured layers.
"""

from policy.OpenWAMAlpha.openwam.model.architectures.single_system.moe import SingleSystemMoEArchitecture
from policy.OpenWAMAlpha.openwam.model.architectures.single_system.vanilla import SingleSystemVanillaArchitecture

__all__ = [
    "SingleSystemMoEArchitecture",
    "SingleSystemVanillaArchitecture",
]
