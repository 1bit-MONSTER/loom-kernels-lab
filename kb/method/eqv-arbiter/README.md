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
# Weight-equivalent CPU arbiter for a native card's #3158 row - private node (cl-nvfp4)

Loom has no logits, so the gate compares a native card against the CPU port (llama.cpp at the engine pin) on a GGUF that holds the
SAME values: a stock GGUF with the published-quantized tensors replaced by their exact decode.
- Tools: qwen38/eqv_q38.py (decode -> F16 bins + manifest), inkling2/eqv_tensors.py, inkling2/gguf_swap.py (byte copy, small RAM).
- F16 rounding of value x global = 2^-11 relative (accepted for the Inkling arms); MXFP8 x 2^k is exact in BF16.
- ALWAYS check the mapping per tensor: 64 sampled rows vs the stock GGUF's own rows; rel L2 must sit at quantization noise
  (NVFP4 0.094-0.101, FP8 0.027 on Qwen3.8-27B); a permutation reads ~1.1-1.4.
- qwen35 GGUF converter TILES the 48 GDN V heads: GGUF head i = HF head (i % 16) x 3 + i // 16 (16 K heads x 3; found from the data,
  cosine 1.0). Applies to in_proj_z rows, out_proj columns and the V rows of in_proj_qkv (q, k unchanged). Not needed for Loom cards
  reading safetensors (HF order).
- RAM: arbiter mmap + Loom pool must leave 16 GB free (Qwen3.8: 55 + 40 + 16 = 111 of 124 GB -> box-hold both).
- Scoring: engine tools/logprob_agree.py --arbiter cpu --text-only, near-tie rule (#3429); rc=1 under --text-only is the missing-KLD rule
  (Loom carries no log-probs), not a failed row - read the near-tie line.
