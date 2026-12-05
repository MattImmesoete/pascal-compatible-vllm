# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Functional guard for the Pascal-patched Triton build (finding F-5, C6-C).

The Pascal runtime depends on a patched Triton 3.7.1, published as the
``triton-pascal`` release (upstream v3.7.1 plus the commit "Pascal: lower
AtomicRMW using legacy memory ordering", which is REQUIRED for atomics on
sm_61). Stock Triton emits sm_70-only PTX memory-order qualifiers
(``atom.acq_rel.gpu...``), so every Triton-generated atomic fails ``ptxas`` on
a compute capability 6.1 device. An unmodified public 3.7.1 wheel reports the
same version string, so version checks are not enough.

The check is functional: it compiles a one-atomic probe kernel (an int32
``tl.atomic_add``) for ``GPUTarget("cuda", 61, 32)`` down to PTX, on the CPU,
and reads the PTX text. The build is the patched one when every atomic is
emitted without a memory-order qualifier (``.relaxed``, ``.acquire``,
``.release``, ``.acq_rel``) and is bracketed by ``membar`` fences, which is
how the patch lowers atomics below sm_70. The probe stops at the PTX stage
and pins the PTX ISA version, so it needs neither a GPU nor ``ptxas``. Any
build carrying the patch passes, including source builds; the published wheel
and its SHA-256 are information only (``python -m vllm.utils.pascal_triton``
prints the installed wheel's identity).

Semantics
---------
The guard FAILS CLEARLY on the supported sm_61 path and is a strict no-op
everywhere else:

* Device capability positively known to be other than ``(6, 1)`` (Volta and
  newer, P100 / cc 6.0, cc 6.2), or a non-CUDA platform (CPU, ROCm, XPU):
  nothing happens. ``triton`` is not imported, nothing is compiled, nothing
  is raised.
* Capability UNKNOWN on a CUDA platform (the query raised or returned
  nothing): treated like ``(6, 1)``; unknown never implies compatibility
  (D0-C; Phase C failed open here).
* ``(6, 1)`` and the probe PTX shows the patched lowering: proceed silently.
* ``(6, 1)`` and the probe PTX shows a memory-order qualifier or an atomic
  without the ``membar`` brackets (unpatched), or the probe cannot run
  (``triton`` not importable, the compile raised, no atomic in the PTX):
  raise `PascalTritonError` with what was found, the required wheel, how to
  verify, how to install, and how to bypass.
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
loaders (for direct, non-worker use).

Caching: the finding is memoised per process. A decisive verdict (patched or
unpatched) is also stored on disk under ``$VLLM_CACHE_ROOT/pascal_triton/``,
keyed by the probe version, the location and distribution version of the
``triton`` package, and the path, size and mtime of ``triton/_C/libtriton.so``
(where the patch lives), so later worker processes do not recompile the probe.
Replacing or rebuilding Triton changes the key. "Cannot verify" findings are
never stored.

This module imports only the standard library at import time, so its probe and
PTX classifier can be loaded by file path in an environment without vLLM.
"""

import binascii
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import tempfile
from dataclasses import dataclass

logger = logging.getLogger(__name__)

ALLOW_UNVERIFIED_ENV = "PASCAL_TRITON_ALLOW_UNVERIFIED"

# The published wheel (information only; the check itself is functional).
PATCHED_WHEEL = "triton-3.7.1-cp312-cp312-linux_x86_64.whl"
PATCHED_RELEASE = "v3.7.1-pascal.2"
PATCHED_WHEEL_SHA256 = (
    "f7bf925fd69685fd2c286d805139a60497d8bfcce81bd611ac675f7c7a6a29ca"
)
RELEASE_URL = "https://github.com/MattImmesoete/triton-pascal/releases"
PATCH_TITLE = "Pascal: lower AtomicRMW using legacy memory ordering"

# Information only, for the CLI: sha256 (hex) of ``triton/_C/libtriton.so`` as
# recorded in the dist-info RECORD of each published triton-pascal wheel.
KNOWN_RELEASE_LIBTRITON_SHA256: dict[str, str] = {
    "b1a5021e7624fd8ca31b8fcc31b3d05b62c48ff0fe510154cebeab0c76ed88d9": (
        "v3.7.1-pascal.2"
    ),
    "aab0dec684ea90411302cd6387dab5104160ea0d6014948c0dfabbf42aa3aaa3": (
        "v3.7.1-pascal.1"
    ),
}

# Kept for callers that quote the hint in their own messages.
VERIFY_HINT = "run python -m vllm.utils.pascal_triton"

# Bump when the probe kernel, its compile options or the classifier change, so
# verdicts stored on disk by an older probe are not reused.
PROBE_VERSION = 1
# PTX ISA version the probe is lowered for. Pinned so the probe never asks
# ``ptxas`` for its version (8.4 is what the CUDA 12.4 toolkit selects).
PROBE_PTX_VERSION = 84
PROBE_CAPABILITY = 61

# Memory-order (".sem") qualifiers of PTX atom/red. The patch drops them below
# sm_70; stock Triton emits them, and ptxas rejects them for sm_61.
_SEM_QUALIFIERS = frozenset({"relaxed", "acquire", "release", "acq_rel"})


# Plain string processing below (no ``re``): the module must stay loadable by
# file path with the standard library only, and vLLM forbids stdlib ``re``.


def _strip_block_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    """Removes ``/* ... */`` spans from one line; tracks an open comment."""
    out: list[str] = []
    while line:
        if in_comment:
            end = line.find("*/")
            if end < 0:
                return "".join(out), True
            line = line[end + 2 :]
            in_comment = False
        else:
            start = line.find("/*")
            if start < 0:
                out.append(line)
                break
            out.append(line[:start])
            line = line[start + 2 :]
            in_comment = True
    return "".join(out), in_comment


def _atomic_opcode(insn: str) -> str | None:
    """Returns the opcode (``atom.global.gpu.add.u32``) of an atomic, else None."""
    if insn.startswith("@"):
        parts = insn.split(None, 1)
        if len(parts) < 2:
            return None
        insn = parts[1]
    opcode = insn.split(None, 1)[0] if insn else ""
    if opcode.startswith(("atom.", "red.")):
        return opcode
    return None


def _ptx_target(ptx: str) -> str | None:
    for line in ptx.splitlines():
        words = line.split("//", 1)[0].replace(",", " ").split()
        if len(words) >= 2 and words[0] == ".target":
            return words[1]
    return None


class PascalTritonError(RuntimeError):
    """The installed Triton is not the verified Pascal-patched build."""


@dataclass(frozen=True)
class ProbeVerdict:
    """Classification of the probe PTX.

    Attributes:
        patched: True for the patched lowering, False for an unpatched one,
            None when the PTX cannot be classified (no atomic found, wrong
            target).
        detail: Human-readable evidence (the offending or matching lines).

    """

    patched: bool | None
    detail: str


def _ptx_instructions(ptx: str) -> list[str]:
    """Returns the PTX statements, comments, labels and braces removed."""
    out = []
    in_block_comment = False
    for raw in ptx.splitlines():
        line, in_block_comment = _strip_block_comments(raw, in_block_comment)
        line = line.split("//", 1)[0].strip()
        if not line or line in ("{", "}") or line.endswith(":"):
            continue
        out.append(line)
    return out


def classify_probe_ptx(ptx: str) -> ProbeVerdict:
    """Classifies the PTX of the probe kernel as patched or not.

    Patched: the PTX targets sm_61, contains at least one ``atom``/``red``
    instruction, no atomic carries a memory-order qualifier, and each atomic
    is immediately preceded and followed by a ``membar`` instruction.

    Args:
        ptx: PTX text of the probe kernel compiled for sm_61.

    Returns:
        The verdict and its evidence. Pure text processing: no ptxas, no GPU.

    """
    target = _ptx_target(ptx)
    if target != f"sm_{PROBE_CAPABILITY}":
        found = target or "none"
        return ProbeVerdict(
            None, f"probe PTX does not target sm_{PROBE_CAPABILITY} (.target {found})"
        )

    insns = _ptx_instructions(ptx)
    atomics = []
    with_sem = []
    unbracketed = []
    for i, insn in enumerate(insns):
        opcode = _atomic_opcode(insn)
        if opcode is None:
            continue
        atomics.append(insn)
        qualifiers = set(opcode.split(".")[1:])
        if qualifiers & _SEM_QUALIFIERS:
            with_sem.append(insn)
            continue
        before = insns[i - 1] if i > 0 else ""
        after = insns[i + 1] if i + 1 < len(insns) else ""
        if not (before.startswith("membar") and after.startswith("membar")):
            unbracketed.append(insn)

    if not atomics:
        return ProbeVerdict(None, "probe PTX contains no atom/red instruction")
    if with_sem:
        return ProbeVerdict(
            False,
            f"{len(with_sem)}/{len(atomics)} atomics carry a memory-order "
            f"qualifier (sm_70+ only), e.g. {with_sem[0]!r}",
        )
    if unbracketed:
        return ProbeVerdict(
            False,
            f"{len(unbracketed)}/{len(atomics)} atomics are not bracketed by "
            f"membar, e.g. {unbracketed[0]!r}",
        )
    return ProbeVerdict(
        True,
        f"{len(atomics)} atomics without memory-order qualifier, each "
        f"bracketed by membar, e.g. {atomics[0]!r}",
    )


def compile_probe_ptx() -> str:
    """Compiles the one-atomic probe kernel for sm_61 and returns its PTX.

    Runs Triton's own NVIDIA stages (ttir, ttgir, llir, ptx) for
    ``GPUTarget("cuda", 61, 32)`` and stops before the cubin stage, with the
    PTX ISA version pinned, so neither ``ptxas`` nor a GPU is needed. The
    Triton kernel cache is not used (its key asks ``ptxas`` for its version).

    Raises:
        Exception: Whatever import or compile error Triton raises.

    """
    import triton
    import triton.language as tl
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, make_backend

    def pascal_atomic_probe(ptr, val):
        tl.atomic_add(ptr + tl.arange(0, 128), val)

    kernel = triton.jit(pascal_atomic_probe)
    target = GPUTarget("cuda", PROBE_CAPABILITY, 32)
    backend = make_backend(target)
    src = ASTSource(fn=kernel, signature={"ptr": "*i32", "val": "i32"})
    options = backend.parse_options(
        {
            **src.parse_options(),
            "arch": f"sm{PROBE_CAPABILITY}",
            "ptx_version": PROBE_PTX_VERSION,
            "num_warps": 4,
        }
    )
    stages: dict = {}
    backend.add_stages(stages, options, src.language)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = src.make_ir(
        target,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )
    metadata = {"hash": "pascal-triton-probe", "target": target, **options.__dict__}
    for stage in ("ttir", "ttgir", "llir", "ptx"):
        module = stages[stage](module, metadata)
    return str(module)


def _triton_cache_key() -> dict | None:
    """Identity of the installed Triton for the on-disk verdict cache.

    Cheap: locates the package without importing it and stats the compiled
    library; nothing is hashed. Returns None when it cannot be established.
    """
    try:
        spec = importlib.util.find_spec("triton")
        origin = spec.origin if spec is not None else None
        if not origin:
            return None
        site = os.path.dirname(os.path.abspath(origin))
        lib = os.path.join(site, "_C", "libtriton.so")
        st = os.stat(lib)
        try:
            version = importlib.metadata.version("triton")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
    except Exception:  # noqa: BLE001 - no key means no disk cache
        return None
    return {
        "probe_version": PROBE_VERSION,
        "triton_file": os.path.abspath(origin),
        "triton_version": version,
        "libtriton": lib,
        "libtriton_size": st.st_size,
        "libtriton_mtime_ns": st.st_mtime_ns,
    }


def _cache_dir() -> str:
    try:
        import vllm.envs as envs

        root = envs.VLLM_CACHE_ROOT
    except Exception:  # noqa: BLE001 - standalone use without vLLM
        root = os.path.join(
            os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "vllm"
        )
    return os.path.join(root, "pascal_triton")


def _cache_path(key: dict) -> str:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
    return os.path.join(_cache_dir(), f"probe-{digest[:32]}.json")


def _load_cached(key: dict) -> ProbeVerdict | None:
    try:
        with open(_cache_path(key), encoding="utf-8") as f:
            data = json.load(f)
        if data.get("key") != key or not isinstance(data.get("patched"), bool):
            return None
        return ProbeVerdict(data["patched"], str(data.get("detail", "")))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _store_cached(key: dict, verdict: ProbeVerdict) -> None:
    if verdict.patched is None:
        return
    path = _cache_path(key)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(
                    {"key": key, "patched": verdict.patched, "detail": verdict.detail},
                    f,
                )
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    except OSError as exc:
        logger.debug("pascal_triton: verdict not cached on disk: %s", exc)


def _diagnose(use_disk_cache: bool = True) -> list[str] | None:
    """Runs the probe (or reads its stored verdict) and interprets it.

    Returns:
        None when the installed Triton lowers atomics the patched way, else a
        list of human-readable problem lines (never empty).

    """
    key = _triton_cache_key() if use_disk_cache else None
    verdict = _load_cached(key) if key is not None else None
    if verdict is None:
        try:
            ptx = compile_probe_ptx()
        except Exception as exc:  # noqa: BLE001 - any failure = unverifiable
            return [
                "cannot verify: compiling the sm_61 atomic probe failed "
                f"({type(exc).__name__}: {exc})"
            ]
        verdict = classify_probe_ptx(ptx)
        if key is not None:
            _store_cached(key, verdict)
    if verdict.patched:
        return None
    where = ""
    if key is not None:
        where = f" (triton {key['triton_version']} at {key['triton_file']})"
    if verdict.patched is None:
        return [f"cannot verify{where}: {verdict.detail}"]
    return [
        f"the installed Triton{where} lowers atomics for sm_61 without the "
        f"Pascal patch: {verdict.detail}"
    ]


def _message(problems: list[str]) -> str:
    found = "\n".join(f"    {line}" for line in problems)
    return (
        "Pascal (sm_61) execution requires the Pascal-patched Triton build, "
        "but the installed Triton could not be verified as that build.\n"
        f"  Found:\n{found}\n"
        f"  Required: a Triton 3.7.1 build with the commit '{PATCH_TITLE}', "
        f"e.g. the wheel {PATCHED_WHEEL} of the {PATCHED_RELEASE} release at "
        f"{RELEASE_URL} (sha256 {PATCHED_WHEEL_SHA256}). Stock Triton emits "
        "sm_70-only PTX memory-order qualifiers that ptxas rejects on sm_61, "
        "so Triton-generated atomics fail to compile or are lowered wrongly.\n"
        f"  Install:  python -m pip install --no-deps --force-reinstall "
        f"<downloaded {PATCHED_WHEEL}>\n"
        f"  Verify:   python -m vllm.utils.pascal_triton\n"
        f"  Bypass (diagnostics only; kernels may fail or be wrong): set "
        f"{ALLOW_UNVERIFIED_ENV}=1 to turn this error into a warning."
    )


_UNSET = object()
# Memoised finding: ``None`` = verified, else the list of problem lines. Only
# the finding is cached (the raise/warn decision is re-evaluated per call).
_finding: object = _UNSET
_warned = False


def check_patched_triton() -> None:
    """Checks the installed Triton lowers sm_61 atomics the patched way.

    This is the UNCONDITIONAL check: it does not look at the device. Callers
    on shared paths must use `ensure_patched_triton_on_pascal`. ``triton`` is
    imported here, never at module import time. The finding is memoised, so
    the probe runs at most once per process (and not at all when a verdict for
    the same Triton install is stored on disk).

    Raises:
        PascalTritonError: If the installed Triton is not patched or the probe
            cannot establish it, unless ``PASCAL_TRITON_ALLOW_UNVERIFIED=1`` is
            set, in which case a single warning per process is logged instead.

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
    imported, nothing is compiled, nothing is raised). A CUDA platform whose
    capability query raises or returns nothing is treated like sm_61 and
    must present the patched build.

    Args:
        device: The execution target (index or ``torch.device``). Defaults to
            the current CUDA device; a worker passes the device it owns.

    Raises:
        PascalTritonError: See `check_patched_triton`; also raised when the
            capability is unknown and the patched build cannot be verified.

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


def _sha256_file(path: str) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def installed_wheel_identity(hash_file: bool = False) -> list[str]:
    """Describes the installed Triton distribution (information only).

    Reads the dist-info: the ``RECORD`` hash of ``triton/_C/libtriton.so``
    (matched against the published triton-pascal releases) and, when the
    installer recorded it, the source archive and its hash. With
    ``hash_file`` the library is also hashed directly (~800 MB read). Only the
    CLI calls this; worker processes never do.
    """
    lines = []
    try:
        dist = importlib.metadata.distribution("triton")
    except importlib.metadata.PackageNotFoundError:
        return ["no 'triton' distribution metadata found"]
    lines.append(f"distribution: triton {dist.version}")
    recorded = None
    for entry in dist.files or []:
        if str(entry).replace(os.sep, "/") == "triton/_C/libtriton.so":
            if entry.hash is not None and entry.hash.mode == "sha256":
                value = entry.hash.value.replace("-", "+").replace("_", "/")
                raw = binascii.a2b_base64(value + "=" * (-len(value) % 4))
                recorded = raw.hex()
            if hash_file:
                actual = _sha256_file(str(entry.locate()))
                state = (
                    "unreadable"
                    if actual is None
                    else "matches RECORD"
                    if actual == recorded
                    else f"DIFFERS from RECORD ({actual})"
                )
                lines.append(f"libtriton.so file sha256: {state}")
            break
    if recorded is None:
        lines.append("libtriton.so RECORD sha256: not recorded")
    else:
        release = KNOWN_RELEASE_LIBTRITON_SHA256.get(recorded)
        what = (
            f"triton-pascal {release}"
            if release
            else "not a published triton-pascal wheel"
        )
        lines.append(f"libtriton.so RECORD sha256: {recorded} ({what})")
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
    except ValueError:
        direct = None
    if isinstance(direct, dict):
        lines.append(f"installed from: {direct.get('url', '?')}")
        archive_hash = (direct.get("archive_info") or {}).get("hash")
        if archive_hash:
            lines.append(f"source archive hash: {archive_hash}")
    lines.append(
        f"published wheel: {PATCHED_WHEEL} ({PATCHED_RELEASE}, sha256 "
        f"{PATCHED_WHEEL_SHA256}) at {RELEASE_URL}"
    )
    return lines


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m vllm.utils.pascal_triton",
        description="Checks that the installed Triton has the Pascal patch "
        "(compiles an sm_61 atomic probe to PTX; no GPU or ptxas needed).",
    )
    parser.add_argument(
        "--hash",
        action="store_true",
        help="also hash triton/_C/libtriton.so and compare it with the "
        "dist-info RECORD (reads ~800 MB)",
    )
    args = parser.parse_args(argv)
    for line in installed_wheel_identity(hash_file=args.hash):
        print(f"[identity] {line}")
    problems = _diagnose(use_disk_cache=False)
    if problems:
        print(_message(problems))
        return 1
    print("The installed Triton is the Pascal-patched build.")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main())
