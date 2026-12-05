#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

# Editable (development) install of vLLM against the torch already present in
# the environment, WITHOUT weakening the committed dependency pins.
#
# Why not commit a requirements overlay that strips the torch pins:
#   The published requirements (requirements/{cpu,cuda,rocm,xpu}.txt,
#   requirements/build/*, requirements/test/*) and the build-system section of
#   pyproject.toml are the contract for users and CI. Removing torch pins from
#   the tree makes every downstream `pip install vllm` silently pick up
#   whatever torch is already resolved (or the newest one), which breaks
#   version-specific CUDA/triton assumptions and our reproducible builds.
#   An earlier development commit did exactly that and was reverted; the local-build
#   convenience now lives here, on the command line, where it cannot leak.
#
# What this script does:
#   - Verifies a torch installation is importable (and prints its version).
#   - Runs an editable install with `--no-build-isolation --no-deps` so the
#     existing torch is reused and no dependency resolver touches the pins.
#   - Optionally installs dev tooling afterwards with `--no-build-isolation`
#     so torch-dependent packages (e.g. flashinfer) reuse the same torch.
#
# Usage: tools/local_dev_install.sh [--tool uv|pip] [extra args...]
#   Extra args are forwarded to the install command.

TOOL="${VLLM_LOCAL_INSTALL_TOOL:-uv}"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tool)
      TOOL="$2"
      shift 2
      ;;
    --tool=*)
      TOOL="${1#--tool=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${VLLM_LOCAL_INSTALL_PYTHON:-python3}"

if ! "${PYTHON}" -c 'import torch' >/dev/null 2>&1; then
  echo "ERROR: no usable torch found for '${PYTHON}'." >&2
  echo "This script is only for environments that already have a pinned" >&2
  echo "torch installed; for a fresh environment use the normal" >&2
  echo "'pip install -U vllm ...' / requirements flow instead." >&2
  exit 1
fi

TORCH_VERSION="$("${PYTHON}" -c 'import torch; print(torch.__version__)')"
echo "Using existing torch ${TORCH_VERSION} from '${PYTHON}'."

# Editable install: the vLLM extension build itself must not create an
# isolated build env (that would resolve a fresh torch from pyproject's
# build-system pins), and --no-deps keeps the resolver away from the
# requirements pins entirely. Dependencies are expected to be managed by the
# developer's environment, exactly as with the old overlay.
INSTALL_CMD=()
case "${TOOL}" in
  uv)
    INSTALL_CMD=(uv pip install --python "${PYTHON}" --no-build-isolation --no-deps)
    ;;
  pip)
    INSTALL_CMD=("${PYTHON}" -m pip install --no-build-isolation --no-deps)
    ;;
  *)
    echo "ERROR: unsupported tool '${TOOL}' (expected 'uv' or 'pip')." >&2
    exit 1
    ;;
esac

echo "Running: ${INSTALL_CMD[*]} --editable . ${EXTRA_ARGS[*]:-}"
"${INSTALL_CMD[@]}" --editable . "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

echo
echo "Done. Reminder: dev-only dependency changes made here are ephemeral;"
echo "the committed requirements/pyproject pins remain the published contract."
