# Pascal benchmarks

`serve_bench.sh` measures this fork's `vllm serve` on a GGUF with `vllm bench serve`: prefill, decode at 1 to 32
concurrent requests, and mixed loads. Optionally it runs the same workloads against llama.cpp's `llama-server` on the
same GPUs, one engine at a time, with the same memory reservations. `make_charts.py` turns a comparison into the SVG
charts and CSV in [docs/assets/pascal](../../docs/assets/pascal). Results and setup:
[Performance on Pascal GPUs](../../docs/features/pascal_performance.md).

## Run

Replace the `/path/to` placeholders with your files. The GPUs must be idle: each phase refuses to start while any
process uses a GPU. Servers run in their own process group and are stopped by it.

```bash
export GGUF=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   # first shard of the GGUF
export TOKENIZER=Qwen/Qwen4-35B-A3B          # base model: Hugging Face repo id or /path/to/local/base-model
export TOKENIZER_MODE=qwen4                  # Qwen4 models; leave unset for others
export GPUS=0,1                              # CUDA_VISIBLE_DEVICES (PCI order); PP=1 with one GPU

# vLLM only (the default when LLAMA_SERVER is unset); vLLM sizes its own KV cache
benchmarks/pascal/serve_bench.sh

# vLLM and llama.cpp with identical reservations (about 1 hour on two P40s)
export LLAMA_SERVER=/path/to/llama.cpp/build/bin/llama-server
benchmarks/pascal/serve_bench.sh "hw vllm llama"

# optional: MTP speculative decoding (vllm_mtp alone, or both engines)
benchmarks/pascal/serve_bench.sh "vllm_mtp llama_mtp"

# charts and CSV from a comparison
python3 benchmarks/pascal/make_charts.py --results pascal_bench_<time> --out charts \
    --setup "2x Tesla P40 ..." --reservation "Both engines: ..."
```

Each run writes one JSON per workload and a line to `summary.txt` in `$OUT` (default `pascal_bench_<UTC time>`).

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGUF`, `TOKENIZER` | required | model file and base model |
| `LLAMA_SERVER` | unset | path to `llama-server`; unset runs vLLM only |
| `VLLM` | `vllm` | the `vllm` executable of this fork's environment |
| `GPUS`, `PP` | `0,1`, `2` | GPUs and pipeline-parallel size |
| `SLOTS`, `CTX` | `32`, `16384` | concurrent sequences and tokens per request, both engines |
| `KV_POOL`, `KV_BLOCKS` | `163840`, `210` | shared KV pool and the vLLM block count that matches it (comparisons; `MATCH=1` applies them to vLLM-only runs) |
| `MTP_POOL`, `MTP_BLOCKS` | `81920`, `125` | the same for the MTP phases |
| `VLLM_PORT`, `LLAMA_PORT`, `THREADS` | `8000`, `8080`, `8` | server ports and llama.cpp CPU threads |

## What is held equal in a comparison

* **Reservations.** Both engines get `SLOTS` concurrent sequences (32), `CTX` tokens per request (16,384) and one shared
  KV pool of `KV_POOL` tokens (163,840). llama.cpp: `-np SLOTS -kvu -c KV_POOL --kv-unified-per-slot CTX`. vLLM:
  `--max-num-seqs SLOTS --max-model-len CTX --num-gpu-blocks-override KV_BLOCKS`. vLLM reports its pool as
  `GPU KV cache size: N tokens`, computed as blocks / (blocks per full-length request) x CTX; the script stops if N differs
  from `KV_POOL`. For Qwen4-35B-A3B a full-length request takes 21 blocks (25 with MTP), so the pool matches at multiples
  of 16,384 tokens: 210 blocks = 163,840.
* **Pool size.** llama.cpp's compute buffers grow with the pool. Pick the largest pool at which llama.cpp loads without
  "retrying without pipeline parallelism" in its log (the script flags it), then set vLLM's blocks to match.
* **No prompt reuse.** llama.cpp runs with `--no-cache-prompt` (this fork's GGUF path runs without prefix caching);
  every run uses a new `--seed`, so prompts do not share prefixes across runs.
* **Client.** `vllm bench serve` on `/v1/completions`, random prompts, `--ignore-eos`, temperature 0, two warm-up
  requests per run.

## Workloads

| Name | Prompt / output tokens | Concurrency | Reported |
| --- | --- | --- | --- |
| `prefill1_{2048,4096,8192}` | N / 1 | 1 | N / time to first token |
| `prefillc{4,8}_4096` | 4,096 / 1 | 4, 8 | total prompt tokens / duration |
| `decode_c1` | 256 / 512 | 1 | 1000 / time per output token |
| `decode_c{2..32}` | 256 / 256 | 2-32 | total output tokens / duration |
| `mixed_c1_4096` | 4,096 / 512 | 1 | time to first token, decode rate |
| `mixed_c16_2048` | 2,048 / 256 | 16 | total tokens / duration, time to first token |

Prefill prompts are long so that prefill, not request start-up, dominates the time to first token.

## Caveats

* Random prompts with `--ignore-eos` give repetitive continuations, so speculative decoding (MTP) accepts most drafts:
  MTP results are an upper bound.
* The MTP phases use a smaller pool (`MTP_POOL`, 81,920) because llama.cpp's MTP draft context needs its own buffers;
  they skip 16 and 32 concurrent requests, which do not fit vLLM's pool with MTP.
* Each run starts a fresh server. The first launch of this fork on a machine compiles kernels; launch once before
  measuring.
