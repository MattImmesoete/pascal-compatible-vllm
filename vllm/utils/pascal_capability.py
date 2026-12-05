# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capability predicates that scope the Pascal (sm_61) extension paths.

Every Pascal-specific code path that an environment variable or a lowered
capability gate could otherwise expose to other GPUs asks one of these
predicates first, so the answer for any non-Pascal device is the unchanged
upstream behaviour.
"""

import os

import torch

from vllm.platforms import current_platform


def _capability_pair(cap) -> tuple[int, int] | None:
    """Normalises a platform or torch capability to a ``(major, minor)`` pair.

    ``vllm.platforms.interface.DeviceCapability`` is a named tuple, torch's
    ``torch.cuda.get_device_capability`` historically returned a plain tuple
    and newer torch versions a named tuple; both unpack to ``(major, minor)``.
    """
    if cap is None:
        return None
    return tuple(cap)[:2]  # type: ignore[return-value]


def _platform_capability_for(device: int | None):
    """Capability of ``device`` (or the current device) as the platform sees it.

    ``current_platform.get_device_capability()`` defaults to device 0, which on
    a mixed host (a P40 and a 3090 in one process) can be the wrong card. The
    current device is asked explicitly; when CUDA is not initialised the
    platform's own no-context query (NVML-based on CUDA) is the fallback, and
    its default device is then whatever the platform reports for it.
    """
    if device is not None:
        return current_platform.get_device_capability(device)
    try:
        return current_platform.get_device_capability(torch.cuda.current_device())
    except Exception:  # noqa: BLE001 - no CUDA context/driver: ask the platform
        return current_platform.get_device_capability()


def is_pascal_sm61(device=None) -> bool:
    """True when the device reports compute capability EXACTLY (6, 1).

    This is the Tesla P40 / P Pascal part the fork's kernels are built for.
    Everything else -- cc 6.0 (P100), the rest of the 6.x family (6.2+), Volta
    and Turing, Ampere and beyond, ROCm, CPU, XPU and any platform that cannot
    report a capability -- is False, i.e. the unchanged upstream behaviour.

    Args:
        device: The device to ask about. When given, ``torch.cuda`` is queried
            for THAT device. When omitted, the CURRENT device is queried --
            not device 0.

    Mixed-host caveat: on a host with several different GPUs, a call without
    ``device`` can only answer for the current device. A call site that holds
    a tensor or a device must pass it, so the answer tracks the tensor rather
    than whichever card CUDA enumerated first; call sites that run before any
    device context exists necessarily get the platform's default answer.

    """
    if device is not None:
        if not current_platform.is_cuda_alike():
            return False
        try:
            cap = torch.cuda.get_device_capability(device)
        except Exception:  # noqa: BLE001 - no driver/context for that device
            return False
        return _capability_pair(cap) == (6, 1)
    if not current_platform.is_cuda():
        return False
    return _capability_pair(_platform_capability_for(None)) == (6, 1)


PASCAL = "pascal"
NOT_PASCAL = "not_pascal"
UNKNOWN = "unknown"


def pascal_capability_state(device=None) -> str:
    """Tri-state answer to "is the execution target exactly sm_61?".

    Unlike `is_pascal_sm61`, a failed query is reported as ``UNKNOWN`` rather
    than folded into "not Pascal", so a caller that must fail closed (the
    patched-Triton guard) can tell "verified not Pascal" from "could not
    tell".

    Args:
        device: Execution target: a device index or ``torch.device``. When
            omitted the current CUDA device is used; if even that cannot be
            determined, every device the platform can enumerate is asked and
            the answer is ``PASCAL`` if any of them is cc 6.1. This is
            deliberately conservative: a process that hides every device
            (``CUDA_VISIBLE_DEVICES=""``) on a host whose NVML still lists a
            P40 is answered ``PASCAL`` too (no GPU-bound path runs there).

    Returns:
        ``NOT_PASCAL`` for every non-CUDA platform (CPU, ROCm, XPU: nothing to
        query), and for a CUDA device that reports a capability other than
        (6, 1); ``PASCAL`` for exactly (6, 1); ``UNKNOWN`` when the platform is
        CUDA but the capability query raised or returned nothing.

    """
    if not current_platform.is_cuda():
        return NOT_PASCAL
    try:
        pairs = _target_capability_pairs(device)
    except Exception:  # noqa: BLE001 - an unanswerable query is UNKNOWN
        return UNKNOWN
    if not pairs or any(p is None for p in pairs):
        return UNKNOWN
    return PASCAL if any(p == (6, 1) for p in pairs) else NOT_PASCAL


def _target_capability_pairs(device) -> list[tuple[int, int] | None]:
    """Capability pairs for the execution target (see `pascal_capability_state`)."""
    index = getattr(device, "index", device)
    if index is None:
        try:
            index = torch.cuda.current_device()
        except Exception:  # noqa: BLE001 - current device unknown: ask them all
            count = current_platform.device_count()
            if count > 0:
                return [
                    _capability_pair(current_platform.get_device_capability(i))
                    for i in range(count)
                ]
            return [_capability_pair(current_platform.get_device_capability())]
    return [_capability_pair(current_platform.get_device_capability(int(index)))]


def is_pascal_dp4a_family() -> bool:
    """True when the current device is the sm_61 part the DP4A kernels serve.

    Scoped to EXACTLY compute capability (6, 1): the Pascal DP4A kernels are
    built and tuned only for the P40-class parts, cc 6.0 has no DP4A at all,
    and cc >= 7.0 must keep the default Turing+ kernel order. False for ROCm,
    CPU, XPU and any platform that cannot report a capability.
    """
    return is_pascal_sm61()


def pascal_opt_in(name: str) -> bool:
    """Whether the boolean opt-in ``name`` is requested AND can be honoured.

    A ``PASCAL_*`` opt-in is honoured only when the current device reports
    compute capability exactly (6, 1): on any other GPU the environment
    variable is ignored and the upstream behaviour applies, so a stale
    ``PASCAL_*`` setting can never steer a non-Pascal run.

    Args:
        name: Environment variable name. Truthy values are anything set and
            not ``""`` or ``"0"`` (the flags this serves read ``== "1"`` or
            ``!= "0"``/unset).

    Returns:
        True only if the variable is set truthy AND the device is sm_61.

    """
    value = os.environ.get(name)
    if value is None or value in ("", "0"):
        return False
    return is_pascal_sm61()


def pascal_default_on(name: str) -> bool:
    """Whether a Pascal-only behaviour that is ON by default on sm_61 applies.

    For Pascal fixes adopted as the sm_61 default after a bit-identity gate
    (e.g. ``PASCAL_GDN_WIDE_TUNE``, D3-7): True on a device with compute
    capability exactly (6, 1) unless the variable is set to ``"0"`` (or
    ``""``); always False on any other GPU, where the upstream behaviour applies.
    """
    value = os.environ.get(name)
    if value is not None and value in ("", "0"):
        return False
    return is_pascal_sm61()


def pascal_int_override(name: str, default: int) -> int:
    """Safe integer ``PASCAL_*`` override (finding F5).

    Returns ``default`` unless the variable is set AND the current device is
    exactly sm_61 AND the value parses as an integer. Import-time callers use
    this so a malformed value can never raise out of module import on any GPU
    (the variable is simply ignored).
    """
    if not pascal_opt_in(name):
        return default
    try:
        return int(os.environ[name])
    except ValueError:
        return default


def require_pascal_for_opt_in(name: str, value: str, capability) -> None:
    """Raises if a Pascal-only opt-in is requested off an sm_61 device.

    Args:
        name: Environment variable name, for the message.
        value: The requested (non-default) value.
        capability: Compute capability of the device the path would run on --
            a ``(major, minor)`` pair, ``DeviceCapability`` or None.

    Raises:
        ValueError: If the capability is not exactly (6, 1). The caller never
            falls back silently: an explicit opt-in that cannot be honoured is
            an error, not a quiet fallback to the standard path.

    """
    pair = _capability_pair(capability)
    if pair != (6, 1):
        shown = "unknown" if pair is None else f"({pair[0]}, {pair[1]})"
        raise ValueError(
            f"{name}={value!r} selects a Pascal (compute capability 6.1) "
            f"implementation; this device reports compute capability {shown}. "
            f"Unset {name} to use the standard path."
        )
