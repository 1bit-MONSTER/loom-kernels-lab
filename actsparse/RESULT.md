<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# ACTSPARSE-4B result: steps 1-2 (CPU) -> STOP (cl-220, 2026-11-28)

**Verdict: no-go for Qwen3-4B on the shipped Q4_K_M card, both plain and Hadamard-rotated.**
1. **Quality:** no sparsity level is within the owner's KLD budget (+0.01). The lowest arm, 25 % plain, already costs KLD 0.041.
2. **Bytes:** Q4_K/Q6_K's row-major layout lets a decode step skip **0.15-0.5 %** of its weight bytes at 25-60 % sparsity. That's below the noise of any tok/s measurement.

Per the brief ("if the skippable bytes are small, say so and stop"), step 3 (a Loom program) is not started.

## Setup (verified)
- **Model:** Qwen/Qwen3-4B BF16 (HF snapshot 1cfa9a72) on CPU, torch 2.14.1+cpu, 8 threads, nice 19, heavy lock, MemoryMax 16G.
- **Script:** private `~/wt/loom-kernels/actsparse/actsparse_study.py`.
- **Method:** our own implementation of the TEAL idea; no code copied.
  - One magnitude threshold per (layer, site), for 4 sites per block: the q/k/v input, o, gate/up, down.
  - The thresholds are s-quantiles of |x| over 1,024 calibration tokens of `realtext.txt` (the stress-arm text, disjoint from eval).
  - Sparsity is applied at every position: pessimistic versus decode-only.
- **Eval:** the boards' `wiki.test.raw` (sha `aca2f467…`). **5 of 16 chunks x 512 = 2,560 tokens.** The run stopped when ryzen hard-reset at 13:17Z; the per-chunk values were stable (plain25: 0.0430 / 0.0449 / 0.0420 / 0.0412). KLD is mean KL(dense || arm) against the dense BF16 model.
- **Rotation arm:** x' = R x with R = blockdiag(normalised Walsh-Hadamard) x diag(random +-1, seed 0).
  - The blocks are 512 wide where the width isn't a power of two (2560 = 5x512, 9728 = 19x512); o's 4096 is one block.
  - The layer computes W R^T s(R x), i.e. the rotated weights on the sparsified rotated input.
  - Noise floor at s=0 ('rot0'): KLD 0.0010, top-1 99.1 % (bf16 round trip).

## Curve (KLD vs the dense BF16 model, same-top-1 %)
| target sparsity | plain KLD | plain top-1 | rotated KLD | rotated top-1 |
|---|---|---|---|---|
| 25 % | **0.0412** | 93.0 | 0.0570 | 92.1 |
| 40 % | 0.1332 | 86.4 | 0.2131 | 82.5 |
| 50 % | 0.2417 | 80.9 | 0.4598 | 73.0 |
| 60 % | 0.5116 | 71.1 | 1.0164 | 58.8 |

- Achieved element sparsity is within 1-4 points of the target per site; o runs a little higher.
- **Rotation makes it worse at every level** (1.4-2x the KLD). That's expected: a Hadamard rotation spreads outlier energy across channels and makes |x| more uniform. Fewer entries are near zero, so the same zeroed fraction removes more energy.
- For this model, the sparsity-vs-rotation choice is therefore **neither for sparsity**. Rotation's value stays with cl-qat's quantization arm.
- **GSM8K-40 was not run.** It's moot: even the best point is 4x over the KLD budget.

## Bytes model (what a decode step could skip)
Card bytes per token (Q4_K_M GGUF header, unsloth rev 22c9fc8a):
- qkv: Q4_K 278 + Q6_K 37 MiB;
- o: Q4_K 203 MiB;
- gate/up: Q4_K 962 MiB;
- down: Q6_K 351 + Q4_K 241 MiB;
- tied embedding/output: Q6_K 304 MiB.

That's 2,376 MiB in total, **2,071 MiB (87 %) behind the four sparsifiable inputs.**

Skip granularity follows from the layouts, which pack along the input dimension:
- **Q4_K:** 32 contiguous quant bytes = 64 inputs; scales are per 32.
- **Q6_K:** 32 bytes span 128 interleaved inputs.
- **At the 64-byte LPDDR5X burst,** both formats can skip only whole **128-input** groups; at the 128-byte L2 line, it's about one 256-input super-block.

Weight bytes per decode step that are skippable, byte-weighted (measured: the fraction of input groups entirely below threshold):

| arm | per-element (ideal) | 64-input | 128-input | 256-input |
|---|---|---|---|---|
| plain 25 % | 499 MiB (21.0 %) | 4.6 MiB (0.19 %) | 3.6 (0.15 %) | 2.8 (0.12 %) |
| plain 40 % | 791 (33.3 %) | 8.7 (0.37 %) | 5.8 (0.24 %) | 4.2 (0.18 %) |
| plain 50 % | 991 (41.7 %) | 14.5 (0.61 %) | 8.6 (0.36 %) | 6.3 (0.26 %) |
| plain 60 % | 1,201 (50.6 %) | 22.5 (0.95 %) | 12.2 (0.51 %) | 8.5 (0.36 %) |
| rotated 60 % | 1,187 (50.0 %) | 29.6 (1.25 %) | 26.4 (1.11 %) | 24.2 (1.02 %) |

- **The activation zeros are unstructured.** A run of 128 consecutive inputs is almost never all-zero (best site: down at 60 %, 1.2 % of groups).
- **The ideal column is reachable only with a layout change:**
  - every input column's weights must be contiguous, with quantization groups along the OUTPUT dimension (a requantized, column-major copy);
  - cost: +2.0 GiB if prefill keeps the row-major original, or a prefill GEMM on the column-major copy;
  - it also changes the weights' numerics, so it needs its own KLD measurement.
- **Even then the quality bar kills it first:** the cheapest useful point (25 %, 21 % of bytes) costs KLD 0.041.

## Caveats (for the go/no-go on other models)
- **Pessimistic:** sparsity at every position (prefill and decode), not decode-only.
- **One calibration text,** 1k tokens. TEAL calibrates on larger general corpora; a better calibration might shave the KLD but won't bring 0.041 to 0.01.
- **BF16, not the Q4_K card:** the increment is measured on BF16, as the brief's reference.
- **5/16 chunks:** the remaining 11 aren't needed for the verdict; I'll run them on the orchestrator's word (see the ryzen note).

## Go/no-go for other models
- **Dense models with this layout: no-go.** The format, not the model, sets the byte bound.
- **MoE experts (Inkling, Flash-Next):** the same layout bound applies inside each expert's GEMV. The real lever there is already exploited: experts not routed are not read at all.
- **Not recommended** unless a format change (column-grouped weights) is wanted for other reasons.

## Ryzen hard reset at 13:17:02Z
The study (all-core AVX-512 bf16, 8 threads, under its 16G cap) was the running heavy job when ryzen hard-reset. The journal holds no OOM, panic, MCE or thermal line; the last kernel line was 13:16:35Z ('acpi_ec_event_processor hogged CPU'). Correlation, not proven cause, so it isn't restarted without the orchestrator's word.
