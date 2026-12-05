# Installing vLLM for Pascal GPUs (compute capability 6.1)

These steps build this fork for NVIDIA **Pascal** cards (Tesla P40, GTX 10-series, Titan Xp), alone or together with
newer cards. They were run end to end on a fresh clone and a fresh virtual environment (Ubuntu, Python 3.12, CUDA 12.4
toolkit). Model-specific launch notes: [Qwen4 on Pascal](pascal_gguf_qwen4.md), [ERNIE 5.5 on Pascal](pascal_gguf_ernie55.md).

## Why the steps differ from upstream

* **CUDA 12 below 12.8.** `nvcc` 13 has no `sm_61` target, and vLLM's build drops 6.x targets from CUDA 12.8 on. Use a
  CUDA 12.x toolkit below 12.8 (tested: 12.4).
* **torch from the cu126 index.** The torch 2.13 wheel on PyPI is built for CUDA 13, which has no Pascal kernels.
* **Patched Triton 3.7.1.** Stock Triton emits PTX that `ptxas` rejects for atomics on `sm_61`; vLLM refuses to start
  on a Pascal card with an unpatched Triton. Install the wheel from the
  [triton-pascal release](https://github.com/MattImmesoete/triton-pascal/releases) (MIT; source and build recipe in that
  repository). The wheel leaves NVIDIA's CUDA tools and headers out (they are not redistributable) and uses the CUDA
  toolkit you build with: `ptxas` must be on `PATH` (or under `$CUDA_HOME/bin`), `cuda.h` under `$CUDA_HOME/include`,
  `/usr/local/cuda/include` or `/usr/include`. `python -m vllm.utils.pascal_triton` checks the installed Triton.
* **No CUDA 13-only packages.** `requirements/cuda.txt` pulls packages that exist only for CUDA 13 (FlashInfer, CUTLASS
  DSL, Humming kernels, TileLang, QuACK, TokenSpeed). `requirements/pascal.txt` is the same list without them.
* **Source build only.** No precompiled `sm_61` wheel is published.

## Steps

```bash
git clone <this repository> vllm && cd vllm
uv venv -p 3.12 .venv && source .venv/bin/activate

# 1. torch for CUDA 12.6
uv pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
# 2. the patched Triton (replaces the triton torch pulled in)
uv pip install --reinstall-package triton ./triton-3.7.1-cp312-cp312-linux_x86_64.whl  # from the triton-pascal release
# 3. runtime and build requirements without the CUDA 13-only packages
uv pip install -r requirements/pascal.txt
grep -v '^torch' requirements/build/cuda.txt > /tmp/build_reqs.txt && uv pip install -r /tmp/build_reqs.txt
# 4. build: list 6.1 for Pascal; add the other cards' architectures if the host mixes cards (e.g. "6.1;8.6")
TORCH_CUDA_ARCH_LIST="6.1" MAX_JOBS=8 uv pip install --no-build-isolation --no-deps .
# 5. check that the installed Triton is the patched build
python -m vllm.utils.pascal_triton
```

A Pascal-only build took about 6.5 minutes with `MAX_JOBS=8`. The Pascal kernels of the GGUF path are compiled on first
use for the card they run on (cached under `~/.cache`), whatever the architecture list.

## Notes

* Builds that target 6.x leave out FlashAttention 2/3 (they cannot be compiled for 6.x); newer cards in such a build use
  another attention backend.
* Tested architecture lists: `"6.1"` and `"6.1;8.6"`.
* With more than one Pascal card, peer-to-peer copies between them return zeros; the GGUF path sets
  `NCCL_P2P_DISABLE=1` itself for multi-GPU launches with a Pascal card.
* `CUDA_DEVICE_ORDER=PCI_BUS_ID` keeps `CUDA_VISIBLE_DEVICES` and `nvidia-smi` numbering equal on mixed-GPU hosts.
