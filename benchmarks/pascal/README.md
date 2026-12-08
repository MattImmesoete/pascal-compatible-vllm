# Pascal benchmarks

`serve_bench.sh` measures this fork's `vllm serve` on a GGUF with `vllm bench serve`: prefill, decode at 1 to 32
concurrent requests, and mixed loads. Optionally it runs the same workloads against llama.cpp's `llama-server` on the
same GPUs, one engine at a time, with the same memory reservations. `make_charts.py` turns a comparison into the SVG
charts, the CSV and the generated tables (`<name>_table.inc.md`, every measured number the docs quote, formatted as in
the docs) in [docs/assets/pascal](../../docs/assets/pascal). Results and setup:
[Performance on Pascal GPUs](../../docs/features/pascal_performance.md).

## Run

Replace the `/path/to` placeholders with your files. The GPUs must be idle: each phase refuses to start while any
process uses a GPU. Servers run in their own process group and are stopped by it, also on Ctrl-C, a kill or an abort.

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

# charts, CSV and tables from a comparison
python3 benchmarks/pascal/make_charts.py --results pascal_bench_<time> --out charts \
    --setup "2x Tesla P40 ..." --reservation "Both engines: ..."
```

Each run writes one JSON per workload and a line to `summary.txt` in `$OUT` (default `pascal_bench_<UTC time>`).

**GPU temperature and clocks.** Before each server launch the script waits until every GPU in `GPUS` is at or below
`COOL_TEMP` (at most `COOL_WAIT` seconds) and logs the temperatures. During each server run `nvidia-smi` logs
temperature, power, SM and memory clocks, utilization and the thermal and power-cap throttle reasons once a second to
`$OUT/<server run>.gpu.csv`; after the run `summary.txt` gets the maximum temperature, the mean SM clock while busy and
the throttle reasons that were active (with the share of samples). A watchdog aborts the run if a GPU reaches
`MAX_TEMP` or reports hardware or software thermal slowdown: it stops the server, writes `ABORT` to `summary.txt` and
the script exits with status 6. Other exit statuses: 5 when the KV pools differ, 130 or 143 after Ctrl-C or a kill.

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
| `WORKLOADS` | `all` | `prefill` or `decode` runs only that part of the suite |
| `DECODE_CS` | `2 4 8 16 32` | concurrencies of the decode workloads; raise `SLOTS` to match |
| `VLLM_ARGS`, `LLAMA_ARGS` | unset | extra server arguments for one engine (e.g. an int8 KV cache) |
| `SEED_BASE` | `1000` | offset of the per-workload seeds |
| `MAX_TEMP` | `83` | abort at this GPU temperature (C) |
| `COOL_TEMP`, `COOL_WAIT` | `50`, `300` | before each server launch, wait until every GPU is at or below `COOL_TEMP` C, at most `COOL_WAIT` s |

## What is held equal in a comparison

The results published on 2026-12-08 give **each engine its largest KV pool** instead of a matched one: one run per
engine (`PHASES=vllm` with `VLLM_ARGS="--gpu-memory-utilization 0.95 --no-enable-prefix-caching"`, and
`PHASES=llama` with `KV_POOL` set to llama.cpp's largest pool), `SLOTS=64` and `DECODE_CS="2 4 8 16 32 64"` for the
int8 KV comparison. The two result sets are put in one directory (`vllm_*.json`, `llama_*.json`) for `make_charts.py`.
The matched mode below is still the script's default.

* **Reservations.** Both engines get `SLOTS` concurrent sequences (32), `CTX` tokens per request (16,384) and one shared
  KV pool of `KV_POOL` tokens (163,840). llama.cpp: `-np SLOTS -kvu -c KV_POOL --kv-unified-per-slot CTX`. vLLM:
  `--max-num-seqs SLOTS --max-model-len CTX --num-gpu-blocks-override KV_BLOCKS`. vLLM reports its pool as
  `GPU KV cache size: N tokens`, computed as blocks / (blocks per full-length request) x CTX; the script stops if N differs
  from `KV_POOL`. For Qwen4-35B-A3B a full-length request takes 21 blocks (25 with MTP), so the pool matches at multiples
  of 16,384 tokens: 210 blocks = 163,840.
* **Pool size.** llama.cpp's compute buffers grow with the pool. Pick the largest pool at which llama.cpp loads without
  "retrying without pipeline parallelism" in its log (the script flags it), then set vLLM's blocks to match.
* **Same prompts.** Each workload's `--seed` is derived from the workload name (`SEED_BASE` + a checksum of e.g.
  `decode_c8`), so every engine, with or without MTP, gets the same random prompts for the same workload, and different
  workloads get different prompts.
* **No prompt reuse.** llama.cpp runs with `--no-cache-prompt` (this fork's GGUF path runs without prefix caching), and
  no two workloads share prompts.
* **Client.** `vllm bench serve` on `/v1/completions`, random prompts, `--ignore-eos`, temperature 0, two warm-up
  requests per run. Before the measured workloads each server first gets one untimed request at every prompt length
  (256, 2,048, 4,096, 8,192 tokens; recorded as `warmup_*`), so one-time kernel compilation for new shapes does not
  land in the first measured workload.

## Workloads

| Name | Prompt / output tokens | Concurrency | Reported |
| --- | --- | --- | --- |
| `prefill1_{2048,4096,8192}` | N / 1 | 1 | N / time to first token |
| `prefillc{4,8}_4096` | 4,096 / 1 | 4, 8 | total prompt tokens / duration |
| `decode_c1` | 256 / 512 | 1 | decode speed per request (1000 / mean time per output token) and total output tokens/s |
| `decode_c{2..32}` | 256 / 256 | 2-32 | total output tokens/s |
| `mixed_c1_4096` | 4,096 / 512 | 1 | time to first token, decode speed per request |
| `mixed_c16_2048` | 2,048 / 256 | 16 | total tokens / duration, time to first token |

Prefill prompts are long so that prefill, not request start-up, dominates the time to first token.

Two decode metrics, both in `summary.txt` (`decode_per_req_tok/s`, `total_out_tok/s`), the CSV and the tables:

* **Total output tokens/s** (`output_throughput` of `vllm bench serve`): every request's output tokens / run duration.
  It includes the time to first token, so at one request it is a little below the decode speed. The decode and MTP
  charts plot this metric at every concurrency.
* **Decode speed per request**: 1000 / mean time per output token (ms), the time to first token excluded. Reported at
  one request, where it is the speed a single user sees while tokens stream.

## Caveats

* Random prompts with `--ignore-eos` give repetitive continuations, so speculative decoding (MTP) accepts most drafts:
  MTP results are an upper bound.
* The MTP phases use a smaller pool (`MTP_POOL`, 81,920) because llama.cpp's MTP draft context needs its own buffers;
  they skip 16 and 32 concurrent requests, which do not fit vLLM's pool with MTP.
* Each run starts a fresh server. The first launch of this fork on a machine compiles kernels; launch once before
  measuring.
