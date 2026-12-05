# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build-identity machinery shared by the Pascal (sm_61) JIT CUDA loaders.

The Pascal extensions (``pascal_gguf_*``, ``qsa_pascal``, ``pascal_dp4a``)
are compiled at first use with ``torch.utils.cpp_extension.load``.  Every
loader routes through :func:`load_pascal_cuda_extension` so that all builds:

  - target sm_61 explicitly via ``-gencode`` (torch's ``_get_cuda_arch_flags``
    returns ``[]`` once a user flag names an arch, so the codegen target is
    fully determined and never depends on ``TORCH_CUDA_ARCH_LIST`` -- which is
    consequently left untouched, for these and for every later build);
  - build into a directory keyed by a content identity hash (source bytes,
    nvcc flags, torch version, CUDA toolkit version, Python ABI and torch's
    C++ ABI), so a changed kernel or flag set rebuilds instead of silently
    reusing stale objects, two virtualenvs sharing the cache never share a
    build directory, and repeated identical builds reuse the first one across
    processes;
  - are serialized by a lock file so concurrently starting workers (e.g. under
    pipeline parallelism) cannot compile into the same directory at once.
"""

import hashlib
import os
import subprocess
import sys
import sysconfig

import regex as re
import torch

# The arch the Pascal-only kernels (SIMT QSA, DP4A) build for.
_PASCAL_GENCODE = "-gencode=arch=compute_61,code=sm_61"

# Arch-neutral kernels (the streamed-GGUF expert kernels) use __dp4a, so sm_61 is
# their floor; they build for the device they run on.
_MIN_DEVICE_ARCH = (6, 1)


def device_gencode(device: "torch.device | int | None" = None) -> str:
    """``-gencode`` flag for the architecture of ``device`` (default: current).

    On an sm_61 device this is exactly ``_PASCAL_GENCODE``, so an sm_61 build of an
    arch-neutral kernel has the same flags, hash and build directory as before.

    Raises:
        ValueError: If the device is below sm_61 (no ``__dp4a``).

    """
    if device is None:
        device = torch.cuda.current_device()
    major, minor = tuple(torch.cuda.get_device_capability(device))[:2]
    if (major, minor) < _MIN_DEVICE_ARCH:
        raise ValueError(
            f"compute capability {major}.{minor} is below 6.1; the streamed-GGUF "
            "kernels need __dp4a"
        )
    return f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"


def pascal_cuda_cflags(
    extra_cflags: tuple[str, ...] | list[str] | None = None,
    gencode: str | None = None,
) -> list[str]:
    """Build the nvcc flag list for a JIT build.

    Args:
        extra_cflags: Loader-specific nvcc flags appended after the fixed
            base flags and the gencode.
        gencode: The ``-gencode`` flag; default ``_PASCAL_GENCODE`` (sm_61).
            Arch-neutral kernels pass :func:`device_gencode`.

    Returns:
        The complete nvcc flag list; it always contains one explicit
        ``-gencode`` so the build is independent of ``TORCH_CUDA_ARCH_LIST``.

    """
    return ["-O3", gencode or _PASCAL_GENCODE, *(extra_cflags or ())]


def _cuda_toolkit_version() -> str:
    """Version of the nvcc that ``torch.utils.cpp_extension`` will invoke.

    torch 2.13 exposes no public accessor for it, so the same
    ``<CUDA_HOME>/bin/nvcc --version`` probe its ``_check_cuda_version``
    performs is used, falling back to ``torch.version.cuda`` when nvcc cannot
    be found (in which case the build itself would fail with torch's own
    clear error).
    """
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME:
        nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
        if os.path.exists(nvcc):
            try:
                out = subprocess.check_output(
                    [nvcc, "--version"],
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                )
                m = re.search(r"release (\d+[.]\d+)", out.decode("utf-8", "ignore"))
                if m:
                    return m.group(1)
            except (OSError, subprocess.SubprocessError):
                pass
    return torch.version.cuda or "unknown"


def _abi_identity() -> tuple[str, ...]:
    """Python and C++ ABI of this interpreter and torch build.

    The extension links against both, so an interpreter or torch with another
    ABI (another virtualenv sharing ``VLLM_CACHE_ROOT``) gets its own build
    directory instead of rebuilding (or loading) another one's objects.
    """
    return (
        f"py{sys.version_info[0]}.{sys.version_info[1]}",
        sys.implementation.cache_tag or "",
        str(sysconfig.get_config_var("EXT_SUFFIX") or ""),
        f"cxx11abi={getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', 'unknown')}",
    )


def build_identity_hash(
    name: str,
    sources: list[str],
    cuda_cflags: list[str],
) -> str:
    """Content identity of a Pascal JIT build, as 12 hex chars.

    Args:
        name: Extension (and loader) name; loader constants beyond the
            source/flags enter the hash through it.
        sources: Paths of the compiled sources; their bytes are hashed.
        cuda_cflags: The full nvcc flag list (base flags, gencode, extras).

    Returns:
        A stable short hash over the source contents, the flags, the torch
        version, ``torch.version.cuda``, the toolkit's nvcc version, the
        Python ABI (version, implementation cache tag, ``EXT_SUFFIX``) and
        torch's C++ ABI flag (``_GLIBCXX_USE_CXX11_ABI``).

    """
    h = hashlib.sha256()
    for src in sources:
        with open(src, "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    for flag in cuda_cflags:
        h.update(flag.encode("utf-8"))
        h.update(b"\0")
    for s in (
        name,
        torch.__version__ or "",
        torch.version.cuda or "",
        _cuda_toolkit_version(),
    ):
        h.update(s.encode("utf-8"))
        h.update(b"\0")
    for s in _abi_identity():
        h.update(s.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:12]


def pascal_build_dir(name: str, sources: list[str], cuda_cflags: list[str]) -> str:
    """Build directory for a Pascal JIT extension under ``VLLM_CACHE_ROOT``.

    The directory is ``<cache root>/<name>-<identity hash>``; ``VLLM_CACHE_ROOT``
    (default ``~/.cache/vllm``, honouring ``XDG_CACHE_HOME``) is resolved by
    :mod:`vllm.envs`, exactly like the rest of vLLM's caches.
    """
    from vllm.envs import environment_variables

    root = environment_variables["VLLM_CACHE_ROOT"]()
    digest = build_identity_hash(name, sources, cuda_cflags)
    return os.path.join(root, f"{name}-{digest}")


def load_pascal_cuda_extension(
    name: str,
    sources: list[str],
    extra_cflags: tuple[str, ...] | list[str] | None = None,
    for_device: bool = False,
):
    """Build (or reuse) a JIT extension, serialized across workers.

    Args:
        name: Extension name; the build directory is ``<name>-<identity hash>``
            under ``VLLM_CACHE_ROOT``.
        sources: Paths of the compiled sources.
        extra_cflags: Loader-specific nvcc flags (part of the identity hash).
        for_device: False (default): Pascal-only kernel, built for sm_61. True:
            arch-neutral kernel, built for the current device's architecture
            (:func:`device_gencode`; identical flags on sm_61). The gencode is
            part of the identity hash, so each architecture gets its own build
            directory. One architecture per process: the loaders cache the module.

    Returns:
        The loaded extension module.

    """
    from filelock import FileLock
    from torch.utils.cpp_extension import load as _torch_load

    # Every sm_61 JIT build routes through here: this is the point where a
    # Pascal kernel is ABOUT to be produced, so the patched-Triton identity
    # guard belongs with it (finding F-5). Second line behind
    # Worker.init_device; capability-gated, raises PascalTritonError on sm_61.
    from vllm.utils.pascal_triton import ensure_patched_triton_on_pascal

    ensure_patched_triton_on_pascal()
    cuda_cflags = pascal_cuda_cflags(
        extra_cflags, device_gencode() if for_device else None
    )
    build_dir = pascal_build_dir(name, sources, cuda_cflags)
    os.makedirs(build_dir, exist_ok=True)
    # Lock next to the build directory: concurrent first builds of the same
    # extension (e.g. PP=2 workers starting together) must not race the ninja
    # build inside it.
    with FileLock(build_dir + ".lock"):
        return _torch_load(
            name,
            list(sources),
            extra_cuda_cflags=cuda_cflags,
            build_directory=build_dir,
        )
