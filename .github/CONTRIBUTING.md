# Contributing to vLLM for Pascal GPUs

This repository is an unofficial fork of vLLM that adds NVIDIA Pascal (compute capability 6.1) support and GGUF
serving.

## What is accepted

Pull requests are welcome for a narrow scope, **issue first**:

- bug fixes in the Pascal and GGUF paths;
- GGUF quantization kernels;
- reports and fixes for other `sm_61` hardware.

Open an issue and agree on the approach before writing a non-trivial change. Anything not specific to Pascal belongs in
[upstream vLLM](https://github.com/vllm-project/vllm), whose
[contributing guide](https://docs.vllm.ai/en/latest/contributing) also describes the general workflow.

## Pull requests

- Open them against this repository's default branch, not `main` and not upstream.
- Run `pre-commit` on the files you change (`pre-commit run --files <files>`) and make it pass.
- Sign off every commit (`git commit -s`) to certify the [Developer Certificate of Origin](https://developercertificate.org/), as upstream requires.
- Describe how you tested the change, including the GPUs used. If it was not run on a Pascal GPU, say so.
- If you used AI assistance, say so. You must understand and be able to defend every changed line.
