# Performance on Pascal GPUs

Current measurements of this fork against stock llama.cpp, on the same GGUF, the same hardware, the same client and the
same memory reservations. Status: **experimental**; numbers will change as the Pascal path is optimized and as more
configurations are measured.

## Summary

Qwen4-35B-A3B (Unsloth `UD-Q4_K_XL` GGUF) on two Tesla P40s with pipeline parallelism (`-pp 2`):

* **Concurrent requests:** from 4 concurrent requests up, vLLM delivers 11-28 % more output tokens per second than
  llama.cpp: **185 tokens/s** total decode at 32 concurrent requests (llama.cpp: 145), and **517 tokens/s** under a mixed
  load of 16 concurrent requests (llama.cpp: 427) with less than half the time to first token (8.7 s vs 20.3 s).
* **One request:** llama.cpp is faster without speculative decoding: 43.9 vs 37.7 tokens/s decode and about 1.3x the
  prefill speed. With MTP speculative decoding on both engines, single-request decode is level (57.0 vs 58.8 tokens/s).
* **Cost:** two used Tesla P40s cost about **$570** (median $285 each; see [Hardware](#hardware)).

This makes two P40s a practical host for workloads that keep several requests in flight: agent teams, agent loops and
graphs that run tool calls and sub-tasks in parallel, and multi-user inference. For a single interactive user, llama.cpp
is the faster choice today.

![Total decode throughput vs concurrent requests](../assets/pascal/pascal_qwen4_decode.svg)

![Prefill throughput](../assets/pascal/pascal_qwen4_prefill.svg)

![Mixed load: 16 concurrent requests](../assets/pascal/pascal_qwen4_mixed.svg)

## Results

Measured 2026-12-05. Both engines: 32 slots, 16,384 tokens per request, a shared KV cache pool of 163,840 tokens.

| Workload | vLLM (this fork) | llama.cpp |
| --- | --- | --- |
| Prefill, 1 request of 2,048 tokens: time to first token (prompt tokens/s) | 2.53 s (808) | 1.91 s (1,070) |
| Prefill, 1 request of 4,096 tokens | 4.58 s (894) | 3.40 s (1,206) |
| Prefill, 1 request of 8,192 tokens | 8.78 s (933) | 6.64 s (1,235) |
| Prefill, 4 concurrent requests of 4,096 tokens: prompt tokens/s | 1,000 | 975 |
| Prefill, 8 concurrent requests of 4,096 tokens: prompt tokens/s | 1,005 | 852 |
| Decode, 1 request (256 in, 512 out): tokens/s per request | 37.7 | 43.9 |
| Decode, 2 concurrent (256 in, 256 out): output tokens/s | 59.7 | 65.0 |
| Decode, 4 concurrent | 99.5 | 89.3 |
| Decode, 8 concurrent | 133.0 | 104.2 |
| Decode, 16 concurrent | 155.3 | 125.3 |
| Decode, 32 concurrent | 184.9 | 144.9 |
| Decode, 32 concurrent: mean time to first token | 3.2 s | 6.3 s |
| Mixed, 1 request (4,096 in, 512 out): time to first token, decode tokens/s | 4.6 s, 36.9 | 3.4 s, 42.6 |
| Mixed, 16 concurrent (2,048 in, 256 out): total tokens/s | 517 | 427 |
| Mixed, 16 concurrent: mean time to first token | 8.7 s | 20.3 s |

"Tokens/s per request" is 1000 / mean time per output token; "output tokens/s" counts every request's output over the
run, including the time to first token. All plotted values: [pascal_qwen4.csv](../assets/pascal/pascal_qwen4.csv).

### Speculative decoding (MTP), experimental

Both engines with the GGUF's built-in MTP head, one draft token (vLLM: `--speculative-config` with the batch-size
schedule `[[1, 4, 1], [5, 32, 0]]`; llama.cpp: `--spec-type draft-mtp --spec-draft-n-max 1`). KV pool 81,920 tokens on
both: llama.cpp's MTP draft context needs its own buffers and does not load with 163,840.

![Decode with MTP](../assets/pascal/pascal_qwen4_mtp.svg)

| Decode, output tokens/s | vLLM MTP | llama.cpp MTP | vLLM without MTP |
| --- | --- | --- | --- |
| 1 request (tokens/s per request) | 57.0 | 58.8 | 37.7 |
| 2 concurrent | 74.0 | 76.1 | 59.7 |
| 4 concurrent | 105.0 | 95.7 | 99.5 |
| 8 concurrent | 129.3 | 117.4 | 133.0 |

* These MTP figures are an **upper bound**: random prompts with ignored end-of-sequence tokens produce repetitive text,
  and 85-100 % of the drafts were accepted. Real prompts accept fewer.
* Recommendation: MTP for one to four concurrent requests; without MTP for multi-user hosting. Above four requests the
  schedule stops drafting, but vLLM still runs the draft model each step, which costs 3-12 % throughput (32 concurrent:
  162 tokens/s with MTP and a larger pool, 184.9 without).
* With MTP each request holds more KV cache blocks: at a 163,840-token pool vLLM admits 24 of 32 concurrent requests.

## Hardware

| Component | Reference host |
| --- | --- |
| GPUs | 2x NVIDIA Tesla P40 24 GB (Pascal, compute capability 6.1), 250 W power limit (full power) |
| PCIe | 3.0, one card at x16 and one at x8 (slot limit of this host) |
| CPU | AMD Ryzen Threadripper 2950X (16 cores) |
| Motherboard | MSI X399 Gaming Pro Carbon AC |
| Host RAM | 128 GB DDR4 at 1866 MHz |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0 |
| NVIDIA driver | 580.196.07 |

With two P40s every expert of the model stays on the GPUs, so host RAM speed and the x8 link mostly affect start-up,
not these steady-state numbers. Single-card serving reads experts over PCIe and does depend on both.

Price: Tesla P40, used, median **$285** from 106 eBay US sold listings (excluding shipping), August-November 2026,
as reported by [InsiderLLM](https://insiderllm.com/guides/used-server-gpus-local-ai/) (updated 2026-12-01). The P40 is
passively cooled and needs a fan or shroud in a desktop case; the price excludes cooling and the host.

## Software

| Component | Version |
| --- | --- |
| This fork | vLLM v0.32.0 + Pascal support (this repository) |
| Triton | 3.7.1 with the Pascal patch ([triton-pascal](https://github.com/MattImmesoete/triton-pascal)) |
| PyTorch | 2.13.0+cu126 |
| CUDA toolkit | 12.4 (build) |
| llama.cpp | commit `1579b02`, stock, built for `sm_61` with `GGML_CUDA_FA=ON` |
| Model | Qwen4-35B-A3B, Unsloth `UD-Q4_K_XL` GGUF (2 shards), the same files for both engines |

## Method

* **Same reservations.** Both engines get 32 concurrent sequences, 16,384 tokens per request, and one shared KV pool of
  163,840 tokens. vLLM's own default pool on this host (571,099 tokens) does not fit llama.cpp, whose compute buffers
  grow with the pool (30 GB at that size). 163,840 is the largest size at which llama.cpp keeps pipeline parallelism and
  vLLM's block-granular pool can match it exactly. vLLM's decode and concurrent-prefill results are the same with its default pool within 1 %;
  llama.cpp's concurrent prefill is lower with a large shared pool than with small per-slot caches.
* **Same client and workloads.** `vllm bench serve` against each server's `/v1/completions`, random prompts with a
  fresh seed per run, `ignore_eos`, temperature 0, two warm-up requests per run. llama.cpp runs with
  `--no-cache-prompt` (vLLM's path runs without prefix caching), so every prompt is computed in full.
* **Launches.** vLLM with this fork's defaults (512-token prefill chunks with `-pp 2`; a 2,048-token chunk gives 1-3 %
  more concurrent prefill and is slower for one request). llama.cpp with its default batch sizes (`-b 2048 -ub 2048`
  does not load at this pool size).

  ```bash
  vllm serve <gguf> --tokenizer <base model> -pp 2 --max-model-len 16384 --max-num-seqs 32 \
      --num-gpu-blocks-override 210
  llama-server -m <gguf> -ngl 99 -sm layer -fa on -np 32 -kvu -c 163840 --kv-unified-per-slot 16384 -t 8 \
      --no-cache-prompt
  ```

* **Reproduce:** [benchmarks/pascal](../../benchmarks/pascal/README.md) holds the script that ran these measurements and
  the chart generator.

## Not measured yet

Single-card serving, other GPUs (GTX 10-series, Titan Xp, mixed Pascal and newer cards), other models and quantizations,
and realistic-prompt MTP acceptance. These are on the way; see the status table in the [README](../../README.md).
