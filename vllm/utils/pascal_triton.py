# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Identity guard for the Pascal-patched Triton build (finding F-5, C6-C).

The Pascal runtime depends on a patched Triton 3.7.1, published as the
``triton-pascal`` release (upstream v3.7.1 plus the commit "Pascal: lower
AtomicRMW using legacy memory ordering", which is REQUIRED for atomics on
sm_61). Stock Triton emits sm_70-only PTX memory-order qualifiers, so every
Triton-generated atomic fails ``ptxas`` on a compute capability 6.1 device.
An unmodified public 3.7.1 wheel reports the same version string, so version
checks are not enough -- the identity is anchored on md5s of the binaries the
patch lands in (compiled MLIR lowering + the LLVM tools):
``triton/_C/libtriton.so``, ``triton/FileCheck`` and
``triton/plugins/libMLIRDialectPlugin.so`` (all three differ from the public
3.7.1 wheel). ``python -m vllm.utils.pascal_triton`` runs the check.

Semantics
---------
The guard FAILS CLEARLY on the supported sm_61 path and is a strict no-op
everywhere else:

* Device capability positively known to be other than ``(6, 1)`` (Volta and
  newer, P100 / cc 6.0, cc 6.2), or a non-CUDA platform (CPU, ROCm, XPU):
  nothing happens. ``triton`` is
  not imported, nothing is hashed, nothing is raised.
* Capability UNKNOWN on a CUDA platform (the query raised or returned
  nothing): treated like ``(6, 1)``; unknown never implies compatibility
  (D0-C; Phase C failed open here).
* ``(6, 1)`` and the installed Triton matches the known-good table: proceed
  silently.
* ``(6, 1)`` and the installed Triton is wrong (a file's md5 differs), or its
  identity cannot be established (version not in the table, an identity
  file is missing, ``triton`` not importable): raise `PascalTritonError`
  with the found versus expected md5 of every file, the required wheel, how
  to verify, how to install, and how to bypass.
* Diagnostic mode: with ``PASCAL_TRITON_ALLOW_UNVERIFIED=1`` in the
  environment the same findings are logged as ONE loud warning per process
  instead of raising. Use it only to investigate: kernels that lower atomics
  on sm_61 may fail ``ptxas`` or be wrong. The variable is only read, never
  set.

Where it runs: `ensure_patched_triton_on_pascal` is the capability-gated
entry point. It is called once per process from ``Worker.init_device`` (every
worker process of every executor -- uniproc, multiprocessing including each
PP/TP rank, Ray -- goes through it before any model or kernel exists) and as
a second line at the Pascal checkpoint runtime constructor and the sm_61 JIT
loaders (for direct, non-worker use). The md5 of an ~800 MB library is
computed at most once per process; the finding is memoised.
"""

import hashlib
import logging
import os

logger = logging.getLogger(__name__)

ALLOW_UNVERIFIED_ENV = "PASCAL_TRITON_ALLOW_UNVERIFIED"

PATCHED_WHEEL = "triton-3.7.1-cp312-cp312-linux_x86_64.whl"
PATCHED_WHEEL_SHA256 = (
    "b419a932f8e18be6d77330a534ac59847bc107066424c62b3b06c693b3ec4709"
)
RELEASE_URL = "https://github.com/MattImmesoete/triton-pascal/releases"
PATCH_TITLE = "Pascal: lower AtomicRMW using legacy memory ordering"

# Known-good md5s of the patched binaries (unchanged since the build that was
# validated on 2026-11-05; the release wheel ships the same three files).
# Keyed by the version string ``triton.__version__`` reports.
KNOWN_GOOD_TRITON_MD5: dict[str, dict[str, str]] = {
    "3.7.1": {
        "_C/libtriton.so": "03dbe9abff8b93ab198a8aa59b1fbd5a",
        "FileCheck": "86f4d73840085233948b7e96aa1f8121",
        "plugins/libMLIRDialectPlugin.so": "fa2673fc205eb6cf48a528fc7f0fce22",
    },
}

# Kept for callers that quote the hint in their own messages.
VERIFY_HINT = "run python -m vllm.utils.pascal_triton"


class PascalTritonError(RuntimeError):
    """The installed Triton is not the verified Pascal-patched build."""


_UNSET = object()
# Memoised finding: ``None`` = verified, else the list of problem lines. Only
# the finding is cached (the raise/warn decision is re-evaluated per call).
_finding: object = _UNSET
_warned = False


def _md5(path: str) -> str | None:
    """Returns the md5 hex digest of ``path`` or None if it is unreadable."""
    try:
        digest = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _diagnose() -> list[str] | None:
    """Compares the installed Triton to the known-good table.

    Returns:
        None when the installed Triton is the verified patched build, else a
        list of human-readable problem lines (never empty).

    """
    try:
        import triton
    except Exception as exc:  # noqa: BLE001 - any import failure = unverifiable
        return [f"triton is not importable ({type(exc).__name__}: {exc})"]

    version = str(triton.__version__)
    known = KNOWN_GOOD_TRITON_MD5.get(version)
    if known is None:
        return [
            f"Triton version {version!r} has no known-good md5 table "
            f"(known versions: {sorted(KNOWN_GOOD_TRITON_MD5)}); its identity "
            "cannot be verified"
        ]

    site = os.path.dirname(os.path.abspath(triton.__file__))
    problems = []
    for rel, expected in sorted(known.items()):
        got = _md5(os.path.join(site, rel))
        if got is None:
            problems.append(
                f"triton/{rel}: MISSING or unreadable (expected md5 {expected})"
            )
        elif got != expected:
            problems.append(f"triton/{rel}: md5 {got} != expected {expected}")
    if problems:
        problems.insert(0, f"Triton {version} at {site}:")
    return problems or None


def _message(problems: list[str]) -> str:
    found = "\n".join(f"    {line}" for line in problems)
    return (
        "Pascal (sm_61) execution requires the Pascal-patched Triton build, "
        "but the installed Triton could not be verified as that build.\n"
        f"  Found:\n{found}\n"
        f"  Required: the Pascal-patched Triton wheel {PATCHED_WHEEL} from "
        f"{RELEASE_URL} (sha256 {PATCHED_WHEEL_SHA256}; commit "
        f"'{PATCH_TITLE}'). Stock Triton emits "
        "sm_70-only PTX memory-order qualifiers that ptxas rejects on sm_61, "
        "so Triton-generated atomics fail to compile or are lowered wrongly.\n"
        f"  Install:  python -m pip install --no-deps --force-reinstall "
        f"<downloaded {PATCHED_WHEEL}>\n"
        f"  Verify:   python -m vllm.utils.pascal_triton\n"
        f"  Bypass (diagnostics only; kernels may fail or be wrong): set "
        f"{ALLOW_UNVERIFIED_ENV}=1 to turn this error into a warning."
    )


def check_patched_triton() -> None:
    """Checks the installed Triton is the Pascal-patched build.

    This is the UNCONDITIONAL identity check: it does not look at the device.
    Callers on shared paths must use `ensure_patched_triton_on_pascal`.
    ``triton`` is imported here, never at module import time. The finding is
    memoised, so the binaries are hashed at most once per process.

    Raises:
        PascalTritonError: If the installed Triton is not the known-good
            patched build or its identity cannot be established, unless
            ``PASCAL_TRITON_ALLOW_UNVERIFIED=1`` is set, in which case a
            single warning per process is logged instead.

    """
    global _finding, _warned
    if _finding is _UNSET:
        _finding = _diagnose()
    problems = _finding
    if problems is None:
        return
    assert isinstance(problems, list)
    message = _message(problems)
    if os.environ.get(ALLOW_UNVERIFIED_ENV) == "1":
        if not _warned:
            _warned = True
            logger.warning(
                "%s=1: continuing on sm_61 WITHOUT a verified patched "
                "Triton (diagnostic mode).\n%s",
                ALLOW_UNVERIFIED_ENV,
                message,
            )
        return
    raise PascalTritonError(message)


def ensure_patched_triton_on_pascal(device=None) -> None:
    """Runs `check_patched_triton` unless the target is verified not sm_61.

    Fails closed: the check is skipped only when the capability of the
    execution target is POSITIVELY known to be something other than (6, 1), or
    the platform is not CUDA at all (CPU, ROCm, XPU: ``triton`` is not
    imported, nothing is hashed, nothing is raised). A CUDA platform whose
    capability query raises or returns nothing is treated like sm_61 and
    must present the verified patched build.

    Args:
        device: The execution target (index or ``torch.device``). Defaults to
            the current CUDA device; a worker passes the device it owns.

    Raises:
        PascalTritonError: See `check_patched_triton`; also raised when the
            capability is unknown and the Triton identity cannot be verified.

    """
    from vllm.utils.pascal_capability import (
        NOT_PASCAL,
        UNKNOWN,
        pascal_capability_state,
    )

    state = pascal_capability_state(device)
    if state == NOT_PASCAL:
        return
    if state != UNKNOWN:
        check_patched_triton()
        return
    try:
        check_patched_triton()
    except PascalTritonError as exc:
        raise PascalTritonError(
            "The compute capability of the execution target could not be "
            "determined, so sm_61 cannot be ruled out; the patched-Triton "
            "check was therefore applied and failed.\n" + str(exc)
        ) from exc


if __name__ == "__main__":
    import sys

    problems = _diagnose()
    if problems:
        print(_message(problems))
        sys.exit(1)
    print("The installed Triton is the Pascal-patched build.")
