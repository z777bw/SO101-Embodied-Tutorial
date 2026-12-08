from types import SimpleNamespace

import jax
from flax import nnx

from .openpi.models.model import restore_params
from .openpi.models.pi0_align import Pi0Align
from .openpi.models.pi0_config import Pi0Config


def _jax_device(device):
    platform, _, index = str(device).partition(":")
    return jax.devices("gpu" if platform == "cuda" else platform)[int(index or 0)]


def build(device="cpu"):
    cfg = SimpleNamespace(
        model=Pi0Config(pi05=True),
        vggt_dim=1024,
        vla_layers_align=12,
        vla_adapt_layers_align=False,
        vggt_adapt_layers_align=False,
        iSF_zscore=False,
        use_vlm_norm=True,
        align_loss_coeff=0.5,
    )

    def create():
        return Pi0Align(cfg, nnx.Rngs(0))

    if str(device) == "meta":
        return nnx.eval_shape(create)
    with jax.default_device(_jax_device(device)):
        return create()


def load(directory, device="cpu"):
    from .openpi.shared.array_typing import check_pytree_equality

    with jax.default_device(_jax_device(device)):
        graph, state = nnx.split(build(device="meta"))
        params = restore_params(
            directory / "params",
            sharding=jax.sharding.SingleDeviceSharding(_jax_device(device)),
        )
        check_pytree_equality(
            expected=state.to_pure_dict(),
            got=params,
            check_shapes=True,
            check_dtypes=False,
        )
        state.replace_by_pure_dict(params)
        return nnx.merge(graph, state)
