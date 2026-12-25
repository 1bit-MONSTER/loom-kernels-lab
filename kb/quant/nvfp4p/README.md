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
# NVFP4, as published (`nvfp4p`) - private node (cl-nvfp4, engine#3333)

modelopt / Thinking Machines NVFP4 read straight from the published safetensors: no repack, no dequantized copy.

## Layout (checked on real bytes: native/tests/check_layouts.py; Inkling-2-Mini@b85c3cfa, nvidia/Qwen3.8-27B-NVFP4@482ca0f3)
- `X.weight` U8 `[N, K/2]`: element `2j` = LOW nibble of byte `j`, `2j+1` = high (consecutive pairs; same as Quark mxfp4s).
- `X.weight_scale` F8_E4M3 `[N, K/16]`: one E4M3 per 16 consecutive elements (2 per 32-group).
- Global: modelopt = scalar F32 `X.weight_scale_2`; Inkling experts = per-expert amax/denominator (2688).
- Value = E2M1(code) x E4M3(scale) x global. 4.5 bits/weight + one f32 per tensor.
- unsloth's ggml NVFP4 GGUF holds the SAME scale bytes but REORDERED nibbles (j, j+8) and `.scale` = amax/den: same values, never
  the same bytes -> kernels read the published layout; a GGUF repack is never byte-preserving.

## Decode trick
Doubled E2M1 codebook as int8 (-12..12) x UE4M3 (= E4M3 x 0.5) is exact; `vector.interleave<0>` yields the published order.
q8-activation dot4i chains over a 32-group split at slice 4 (two scales): pa = da x g x (d0 x lo + d1 x hi). No exact single-scale fold exists.

## fp8 WMMA prefill: NOT exact
E2M1 x E4M3 (mantissa bits) does not fit an fp8 byte; the Quark card's *_f8 table GEMMs are exact for MXFP4 only. NVFP4 prefill uses
f16-staged GEMMs (E2M1 x E4M3 is exact in f16; the global folds into the per-row inverse).

## Kernels + measured (vs f64 on published bytes)
| kernel (generator) | device | result |
|---|---|---|
| GEMV g_mv_nvpub_k*_r{1,4,8} (native/gen_nvpub_gemv.py, big-K strided path K/32 > 256) | gfx1201 / gfx1151 | 1.0-1.8e-07 |
| same, N=16384 K=4096 kernel alone | gfx1151 | 192-220 GB/s = 84-96 % of 228 GB/s |
| same | gfx1201 | R=8 517-521 GB/s (~81 % of 640) |
| GEMM g_gemm_nvpub* (native/gen_nvpub_gemm.py) 64/128/256 tiles | gfx1201 / gfx1151 | 6.7-8.1e-07 / 2.97-4.14e-06 |
| MoE dn / gu (native/gen_native_moe.py) | both | 1.3-1.4e-07 / 1.7-6.4e-07 |
| MoE prefill m128i (native/gen_native_moe_gemm.py) | gfx1151 | gdn 4.1e-04 f16 out (>= 99.75 % f16-equal), ggu 3.1e-04 |
| Quark-card twins: values / icodes / store GEMM (qwen38/gen_nvfp4_from_mxfp4s.py) | gfx1151 | 1.2-1.3e-07 / 0.9-1.3e-07 / 9.0-9.5e-06 |
| SwiGLU f16 twin | gfx1151 | 1.33 / 1.61e-05 vs a 1e-5 bar (open; not needed by the Qwen3.8 card: its f16 path = 2 GEMMs + silu_mul) |
| head twin g_head_nv_* (verify q8 + proposal Q4_0 normalised; full lm_head at the global row) | - | not yet run on device |
