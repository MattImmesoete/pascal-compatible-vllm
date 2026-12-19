# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linear kernels for group-quantized affine 4-bit weights (see :mod:`.base`)."""

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

from .base import (
    SUPPORTED_GROUP_SIZES,
    AffineW4LayerConfig,
    AffineW4LinearKernel,
    dequantize_affine_w4,
    unpack_codes,
)

logger = init_logger(__name__)

__all__ = [
    "SUPPORTED_GROUP_SIZES",
    "AffineW4LayerConfig",
    "AffineW4LinearKernel",
    "choose_affine_w4_kernel",
    "dequantize_affine_w4",
    "unpack_codes",
]


def _candidate_kernels(c: AffineW4LayerConfig) -> list[type[AffineW4LinearKernel]]:
    # Imported lazily: the kernel modules pull in Triton and the JIT helpers.
    from .pascal_dp4a import PascalDP4AW4A8LinearKernel
    from .pascal_fma import PascalFmaW4A16LinearKernel
    from .triton_w4a16 import TritonW4A16AffineLinearKernel

    # Priority order.  W4A8 kernels are only candidates when int8 activations
    # were requested; the W4A16 kernel is the portable fallback for both.
    kernels: list[type[AffineW4LinearKernel]] = []
    if c.int8_activations:
        kernels.append(PascalDP4AW4A8LinearKernel)
    kernels.append(PascalFmaW4A16LinearKernel)
    kernels.append(TritonW4A16AffineLinearKernel)
    return kernels


def choose_affine_w4_kernel(c: AffineW4LayerConfig) -> type[AffineW4LinearKernel]:
    """Picks the first kernel that can run ``c`` on the current device.

    Honors ``VLLM_DISABLED_KERNELS`` (kernel class names).

    Raises:
        ValueError: If no kernel can implement the configuration.

    """
    capability = current_platform.get_device_capability()
    cc = capability.to_int() if capability is not None else None
    reasons = []
    for kernel in _candidate_kernels(c):
        if kernel.__name__ in envs.VLLM_DISABLED_KERNELS:
            reasons.append(f"{kernel.__name__} disabled by VLLM_DISABLED_KERNELS")
            continue
        if cc is not None and kernel.get_min_capability() > cc:
            reasons.append(
                f"{kernel.__name__} needs capability "
                f"{kernel.get_min_capability()}, device has {cc}"
            )
            continue
        ok, reason = kernel.can_implement(c)
        if ok:
            logger.info_once("Using %s for affine W4 linear layers", kernel.__name__)
            return kernel
        reasons.append(f"{kernel.__name__} cannot implement it: {reason}")
    raise ValueError(
        "No kernel can run this affine W4 layer:\n  " + "\n  ".join(reasons)
    )
