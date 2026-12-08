# Performance on Pascal GPUs

Current measurements of this fork against stock llama.cpp, on the same GGUF, the same hardware and the same client.
Status: **experimental**; numbers will change as the Pascal path is optimized and as more configurations are measured.

> [!WARNING]
> **Known limits.**
>
> * The fastest figures need **opt-in** settings (int8 KV cache and int8 "DP4A" kernels, listed under
>   [Method](#method)). They are checked on Qwen4 only; see [Accuracy](#accuracy) for what they cost.
> * Two validated model architectures: Qwen4-35B-A3B and ERNIE 5.5. Other GGUF models do not run on this path yet.
> * All figures are text-only; image input (Qwen4) is experimental and not benchmarked.
> * All figures are with prefix caching off (the default), so every prompt is computed in full.
> * One hardware configuration measured: two Tesla P40s in one host (see [Hardware](#hardware)).
> * Source build only: no precompiled wheel ([install](pascal_install.md)).

## Summary

Qwen4-35B-A3B (Unsloth `UD-Q4_K_XL` GGUF) on two Tesla P40s with pipeline parallelism (`-pp 2`). With an int8 KV cache
and int8 arithmetic on both engines (vLLM `int8_per_token_head` plus DP4A kernels; llama.cpp `q8_0`):

* **Concurrent requests:** **272 output tokens/s** at 64 concurrent requests (llama.cpp: 142), and 19-92 % more than
  llama.cpp from 4 concurrent requests up. Under a mixed load of 16 requests: 742 total tokens/s (llama.cpp: 422) and a
  first token after 4.7 s instead of 20.1 s.
* **Prefill:** 1.4x llama.cpp's speed for one prompt and about 2x for several at once (1,848 against 898 prompt
  tokens/s with 8 x 4,096).
* **KV cache:** 1,090,166 tokens for vLLM; llama.cpp's largest pool here was 81,920 at 64 slots.
* **One request:** llama.cpp still decodes faster (43.4 against 37.3 tokens/s); two requests are about even.
* **Hardware cost:** two used Tesla P40s cost about **$570** (median $285 each), two used RTX 3090s about $3,300
  (median $1,650 each), 48 GB of GPU memory either way (see [Hardware](#hardware)).

With the FP16 KV cache and FP32 activations (this fork's defaults) the picture is more modest: 185 tokens/s at 32
concurrent requests (llama.cpp 148), 9-26 % ahead from 4 requests up, and slower single-prompt prefill than llama.cpp.

This makes two P40s a practical host for local inference (private data, no rate limits, hardware you own) of workloads
that keep several requests in flight: agent teams, agent loops and graphs that run tool calls and sub-tasks in
parallel, and multi-user inference. For a single interactive user, llama.cpp is the faster choice today (see
[llama.cpp, fairly](#llamacpp-fairly)).

## Results: int8 KV cache, int8 arithmetic

Measured 2026-12-08. 64 slots, 16,384 tokens per request, MTP off, each engine with its largest KV pool.

![Total decode throughput vs concurrent requests](../assets/pascal/pascal_qwen4_decode.svg)

![Prefill throughput](../assets/pascal/pascal_qwen4_prefill.svg)

![Mixed load: 16 concurrent requests](../assets/pascal/pascal_qwen4_mixed.svg)

| Workload | vLLM (this fork) | llama.cpp |
| --- | --- | --- |
| Prefill, 1 request of 2,048 tokens: time to first token (prompt tokens/s) | 1.34 s (1,529) | 1.90 s (1,078) |
| Prefill, 1 request of 4,096 tokens | 2.48 s (1,655) | 3.39 s (1,209) |
| Prefill, 1 request of 8,192 tokens | 4.70 s (1,744) | 6.64 s (1,234) |
| Prefill, 4 concurrent requests of 4,096 tokens: prompt tokens/s | 1,830 | 965 |
| Prefill, 8 concurrent requests of 4,096 tokens: prompt tokens/s | 1,848 | 898 |
| Decode, 1 request (256 in, 512 out): decode speed per request (1000 / time per output token) | 37.3 | 43.4 |
| Decode, 1 request: total output tokens/s | 36.6 | 41.9 |
| Decode, 2 concurrent (256 in, 256 out): total output tokens/s | 62.9 | 63.8 |
| Decode, 4 concurrent | 108.2 | 90.9 |
| Decode, 8 concurrent | 148.2 | 103.9 |
| Decode, 16 concurrent | 186.0 | 125.0 |
| Decode, 32 concurrent | 229.0 | 146.1 |
| Decode, 64 concurrent | 271.9 | 141.9 |
| Decode, 32 concurrent: mean time to first token | 1.7 s | 6.6 s |
| Mixed, 1 request (4,096 in, 512 out): time to first token, decode speed per request | 2.5 s, 36.4 | 3.4 s, 40.7 |
| Mixed, 16 concurrent (2,048 in, 256 out): total tokens/s | 742 | 422 |
| Mixed, 16 concurrent: mean time to first token | 4.7 s | 20.1 s |

All values: [pascal_qwen4.csv](../assets/pascal/pascal_qwen4.csv).

## Results: FP16 KV cache

Measured 2026-12-08. 32 slots, 16,384 tokens per request. vLLM here computes with FP32 activations (its default);
llama.cpp always rounds activations to int8, so this is not equal arithmetic.

![Total decode throughput vs concurrent requests, FP16 KV cache](../assets/pascal/pascal_qwen4_fp16_decode.svg)

| Workload | vLLM (this fork) | llama.cpp |
| --- | --- | --- |
| Prefill, 1 request of 2,048 tokens: time to first token (prompt tokens/s) | 2.51 s (817) | 1.90 s (1,079) |
| Prefill, 1 request of 4,096 tokens | 4.57 s (897) | 3.38 s (1,211) |
| Prefill, 1 request of 8,192 tokens | 8.67 s (945) | 6.58 s (1,245) |
| Prefill, 4 concurrent requests of 4,096 tokens: prompt tokens/s | 996 | 972 |
| Prefill, 8 concurrent requests of 4,096 tokens: prompt tokens/s | 1,003 | 903 |
| Decode, 1 request (256 in, 512 out): decode speed per request (1000 / time per output token) | 37.4 | 44.0 |
| Decode, 1 request: total output tokens/s | 36.1 | 42.5 |
| Decode, 2 concurrent (256 in, 256 out): total output tokens/s | 59.4 | 65.0 |
| Decode, 4 concurrent | 99.3 | 90.7 |
| Decode, 8 concurrent | 132.4 | 105.5 |
| Decode, 16 concurrent | 153.6 | 128.5 |
| Decode, 32 concurrent | 184.6 | 148.3 |
| Decode, 32 concurrent: mean time to first token | 3.2 s | 6.8 s |
| Mixed, 1 request (4,096 in, 512 out): time to first token, decode speed per request | 4.5 s, 36.6 | 3.4 s, 42.7 |
| Mixed, 16 concurrent (2,048 in, 256 out): total tokens/s | 516 | 431 |
| Mixed, 16 concurrent: mean time to first token | 8.8 s | 20.2 s |

All values: [pascal_qwen4_fp16.csv](../assets/pascal/pascal_qwen4_fp16.csv).

FP16 KV with vLLM's int8 kernels gave nearly the same speed as the int8 KV cache (231.7 tokens/s at 32 concurrent
requests, 1,756 prompt tokens/s for one 8,192-token prompt), so the KV cache format is a choice between capacity and
precision, not speed.

"Decode speed per request" is 1000 / mean time per output token: the speed at which one request's tokens stream, the
time to first token excluded. "Total output tokens/s" counts every request's output tokens over the run, including the
time to first token; the decode charts plot it at every concurrency.

## What each setting contributes

* **Prefill** (one 32k prompt, FP16 KV): FP32 927 tokens/s, int8 dense layers 1,008, int8 experts 1,395, both 1,587.
* **Decode:** the int8 decode kernel covers the dense layers and output head in steps of 8 tokens or more. Time per
  output token, int8 against FP32 arithmetic: the same at 1-4 concurrent requests, 6 % faster at 8, 17 % at 16, 21 % at
  32. The rest of the total-throughput gain at low concurrency comes from faster prefill.
* **int8 KV cache:** 1.8x the tokens in the same memory, no measurable speed cost.

## Accuracy

Teacher-forced log-probabilities against llama.cpp with exact (FP32) arithmetic on the same GGUF, three prompts; the
bar is llama.cpp's own default arithmetic against that reference (0.170 / 0.120 / 0.112, lower is better).

| vLLM setting | Mean absolute log-probability difference | Within the bar |
| --- | --- | --- |
| FP16 KV, FP32 activations (default) | 0.158 / 0.083 / 0.088 | yes |
| int8 KV | 0.164 / 0.083 / 0.088 | yes |
| int8 prefill kernels (experts and dense) | 0.155 / 0.100 / 0.093 | yes |
| int8 decode kernel (every call forced through it) | 0.161 / 0.088 / 0.101 | yes |
| All of the above together | **0.178** / 0.096 / 0.095 | **no, first prompt** |

On 40k- and 130k-token documents (source code) every setting raised the loss by at most 0.17 % over the default and
recalled the same planted facts. Long free-form generation was not scored. The int8 arithmetic also makes results
depend slightly on how requests are batched.

### Speculative decoding (MTP), experimental

Measured 2026-12-05 with the FP16 KV cache, FP32 activations and a matched 163,840-token pool; **not re-run** with the
current kernels. "vLLM without MTP" is from that same run.

Both engines with the GGUF's built-in MTP head, one draft token (vLLM: `--speculative-config` with the batch-size
schedule `[[1, 4, 1], [5, 32, 0]]`; llama.cpp: `--spec-type draft-mtp --spec-draft-n-max 1`). KV pool 81,920 tokens on
both: llama.cpp's MTP draft context needs its own buffers and does not load with 163,840.

![Decode with MTP](../assets/pascal/pascal_qwen4_mtp.svg)

| Decode | vLLM MTP | llama.cpp MTP | vLLM without MTP |
| --- | --- | --- | --- |
| 1 request: decode speed per request (1000 / time per output token) | 56.1 | 59.6 | 37.8 |
| 1 request: total output tokens/s | 52.9 | 56.6 | 36.4 |
| 2 concurrent: total output tokens/s | 73.4 | 73.0 | 59.8 |
| 4 concurrent | 114.7 | 88.7 | 99.8 |
| 8 concurrent | 140.8 | 110.5 | 132.0 |

* These MTP figures are an **upper bound**: random prompts with ignored end-of-sequence tokens produce repetitive text,
  and 85-91 % of the drafts were accepted (vLLM 85-91 %, llama.cpp 87-90 %, per workload from one to eight concurrent
  requests). Real prompts accept fewer.
* In this run vLLM with MTP gave more output tokens per second than vLLM without MTP at one to eight concurrent requests
  (52.9 vs 36.4 at one request, 140.8 vs 132.0 at eight; the runs without MTP used the 163,840-token pool). 16 and 32
  concurrent requests were not measured with MTP. Recommendation: MTP for up to eight concurrent requests; for more,
  measure your own workload. With the schedule above vLLM drafts only at batch sizes up to four, but the draft model
  still runs at larger batches.
* With MTP each request holds more KV cache blocks: in an earlier run with a 163,840-token pool vLLM admitted 24 of 32
  concurrent requests.

Values: [pascal_qwen4_mtp.csv](../assets/pascal/pascal_qwen4_mtp.csv).

## Why the numbers look like this

* **Single-request decode is mostly memory-bound.** Each step reads the active experts' and the dense layers' weights
  from GPU memory, and a P40 has 346 GB/s. With pipeline parallelism one request is on one card at a time while the
  other waits. More requests in flight let both cards work at once and share each weight read, and then arithmetic
  starts to matter, which is where the int8 decode kernel helps.
* **Prefill is compute-bound.** Pascal runs FP16 at 1/64 of its FP32 rate and has no Tensor Cores. Its INT8 DP4A
  instruction does four times the multiply-adds of FP32; the opt-in kernels use it, as llama.cpp does.
* **Under load,** vLLM's continuous batching and 512-token chunked prefill keep both pipeline stages busy: new prompts
  are prefilled in chunks alongside the running decodes.

## llama.cpp, fairly

llama.cpp wins at one request, is even at two, and these runs do not show it at its best for every use:

* **KV pool.** Each engine got the largest pool that works. llama.cpp's compute buffers grow with the pool on this
  model: 163,840 tokens with an FP16 KV cache (32 slots) and 81,920 with q8_0 (64 slots) were the largest at which it
  kept pipeline parallelism. Smaller batch sizes might allow more; not tried. All requests of every workload completed.
* **Prompt cache.** llama.cpp ran with `--no-cache-prompt` to match this fork's default, which has prefix caching off.
  In real multi-turn agent loops llama.cpp's prompt cache skips the repeated prefix, and this fork recomputes it unless
  [prefix caching](pascal_gguf_qwen4.md#prefix-caching) is turned on.
* **Scope.** llama.cpp installs in minutes and supports many more GGUF model architectures.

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
as reported by [InsiderLLM](https://insiderllm.com/guides/used-server-gpus-local-ai/) (updated 2026-12-01); the same
source lists a used RTX 3090 at a median **$1,650**. Two P40s (about $570) and two RTX 3090s (about $3,300) both give
48 GB of GPU memory; the RTX 3090 is a newer generation with Tensor Cores. Prices exclude cooling, power adapters and
the host. The point of this fork is local inference on hardware you own, not a lower price than cloud APIs.

Notes for P40 hosts:

* **Power connector.** The Tesla P40 takes an 8-pin EPS-12V (CPU-style) power connector, not a PCIe 8-pin. Use the
  correct adapter.
* **Cooling.** The P40 is passively cooled and needs a fan or shroud in a desktop case.
* **Peer-to-peer copies** between two P40s return zeros. This fork sets `NCCL_P2P_DISABLE=1` itself for multi-GPU
  launches with a Pascal card.

## Software

| Component | Version |
| --- | --- |
| This fork | vLLM v0.32.0 + Pascal support (this repository, branch `pascal/v0.32.0`, 2026-12-08) |
| Triton | 3.7.1 with the Pascal patch ([triton-pascal](https://github.com/MattImmesoete/triton-pascal)) |
| PyTorch | 2.13.0+cu126 |
| CUDA toolkit | 12.4 (build) |
| llama.cpp | commit `1579b02`, stock, built for `sm_61` with `GGML_CUDA_FA=ON` |
| Model | Qwen4-35B-A3B, Unsloth `UD-Q4_K_XL` GGUF (2 shards), the same files for both engines |

## Method

* **Reservations.** 16,384 tokens per request on both engines; 64 slots for the int8 comparison, 32 for FP16. Each
  engine gets its largest KV pool: vLLM `--gpu-memory-utilization 0.95` (0.94 for FP16 KV with int8 kernels, which ran
  out of memory at 0.95), llama.cpp the sizes above.
* **Same client, workloads and prompts.** `vllm bench serve` against each server's `/v1/completions`, random prompts,
  `ignore_eos`, temperature 0, two warm-up requests per run, and one untimed request per prompt length before the
  measured ones. Each workload's seed is derived from its name, so both engines get the same prompts.
* **Temperature and clocks.** Each server starts once its GPUs are at or below 50 C; temperature, clocks and throttle
  reasons are logged once a second. Both P40s held their 250 W limit with no throttling, at most 44 C.
* **Launches** (the int8 comparison):

  ```bash
  PASCAL_GGUF_EXPERT_DP4A=1 PASCAL_GGUF_DENSE_DP4A=1 PASCAL_GGUF_DECODE_DP4A=1 \
  vllm serve <gguf> --tokenizer <base model> -pp 2 --max-model-len 16384 --max-num-seqs 64 \
      --kv-cache-dtype int8_per_token_head --gpu-memory-utilization 0.95 --no-enable-prefix-caching
  llama-server -m <gguf> -ngl 99 -sm layer -fa on -np 64 -kvu -c 81920 --kv-unified-per-slot 16384 -t 8 \
      --no-cache-prompt -ctk q8_0 -ctv q8_0
  ```

  FP16: the same without the variables and `--kv-cache-dtype`, with 32 slots, and llama.cpp with `-c 163840`.

* **Reproduce:** [benchmarks/pascal](../../benchmarks/pascal/README.md) holds the script that runs these measurements
  (`serve_bench.sh`) and the generator of the charts, CSVs and tables (`make_charts.py`).

## Not measured yet

Single-card serving, other GPUs (GTX 10-series, Titan Xp, mixed Pascal and newer cards), other models and
quantizations, MTP with the current kernels, prefix caching under load, and realistic-prompt workloads. See the status
table in the [README](../../README.md).
