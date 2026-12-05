# Contributing to vLLM for Pascal GPUs

This repository is an unofficial fork of vLLM that adds NVIDIA Pascal (compute capability 6.1) support and GGUF
serving. Contributions here should concern the Pascal and GGUF paths; anything else belongs in
[upstream vLLM](https://github.com/vllm-project/vllm), whose
[contributing guide](https://docs.vllm.ai/en/latest/contributing) also describes the general workflow.

- Run `pre-commit` on the files you change (`pre-commit run --files <files>`) and make it pass.
- Sign off every commit (`git commit -s`) to certify the [Developer Certificate of Origin](https://developercertificate.org/), as upstream requires.
- Describe how you tested the change, including the GPUs used.
