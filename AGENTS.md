# Agent Instructions for vLLM for Pascal GPUs

This repository is an **unofficial fork** of vLLM v0.32.0 that adds NVIDIA Pascal (compute capability 6.1) support and
GGUF serving. It is not the vLLM project.

## Contribution Policy

- **Never open issues or pull requests against `vllm-project/vllm` from this work.** `gh` in a fork can default to the
  upstream repository: always pass `--repo MattImmesoete/pascal-compatible-vllm`, and target the default branch.
- Read [CONTRIBUTING.md](.github/CONTRIBUTING.md) for what is accepted and how.
- A human submitter must understand and defend every changed line. Say that AI assistance was used.
- Check open issues and pull requests here for duplicates first.

## Pascal Rules

- Pascal needs a CUDA 12 toolkit below 12.8 and a cu126 build of torch. CUDA 13 has no `sm_61`.
- **Do not use `VLLM_USE_PRECOMPILED=1` or `--torch-backend=auto`.** Neither gives a Pascal build.
- Triton must be the patched [triton-pascal](https://github.com/MattImmesoete/triton-pascal) build; check it with
  `python -m vllm.utils.pascal_triton`.
- On compute capability below 7.0, 16-bit `tl.atomic_cas` and scalar fp16 `tl.atomic_add` do not compile.
- Peer-to-peer copies between Pascal cards return zeros; keep `NCCL_P2P_DISABLE=1` for multi-GPU launches.
- Changes must not alter behaviour on newer GPUs. Follow upstream vLLM's defaults and flags.
- Do not claim a result on Pascal that was not run on a Pascal GPU: write `UNVERIFIED ON GPU`.

## Development

Install exactly as in [Installing vLLM for Pascal GPUs](docs/features/pascal_install.md). Use `uv` and a virtual
environment, never the system `pip`.

### Tests

```bash
.venv/bin/python -m pytest tests/quantization/pascal_gguf -v
.venv/bin/python -m pytest tests/kernels/test_pascal_skinny_gemm_dispatch.py -v
.venv/bin/python -m pytest tests/models/qwen4_exp tests/models/ernie5_5 -v
```

- Extend existing test files and fixtures before adding new ones.
- Assert observable behaviour; keep one behaviour per test.
- For changes that affect model output, include an accuracy comparison against a reference.
- Put kernel performance work in `benchmarks/`, not in `tests/`.

### Linting and style

```bash
uv pip install -r requirements/lint.txt
pre-commit install
pre-commit run --files <changed files>
```

- Match the existing code style; Python lines are at most 88 characters.
- Keep comments few and short. Use Google-style docstrings.

### Commits

Sign off every commit (`git commit -s`). Add attribution for AI assistance as a trailer, for example
`Co-authored-by: Agent Name`.

## Guides

- Security: [SECURITY.md](SECURITY.md) and [the security guide](docs/usage/security.md).
- Editing these instructions:
  [editing agent instructions](docs/contributing/editing-agent-instructions.md).
