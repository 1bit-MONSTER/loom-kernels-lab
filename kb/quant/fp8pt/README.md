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
# FP8 per tensor / per channel (`fp8pt`) - private node (cl-nvfp4, engine#3333)

- nvidia/Qwen3.8-27B-NVFP4 attention q/k/v/o + GDN in_proj_qkv / in_proj_z / out_proj: F8_E4M3 [N, K] + scalar F32 weight_scale
  (input_scale present, unused by weight-only kernels).
- Per tensor = the MX kernels with E8M0 127 + global = weight_scale, or the card-ABI kernels (qwen38/gen_card_fp8.py): launch
  (n, tokens, accumulate, x, w, ws = the 4 scale bytes, y); one kernel serves the card's t4/t8/t16 variants (tokens generic).
- Prefill: fp8_gemm_twin (qwen38/gen_nvfp4_from_mxfp4s.py, name prefix fp8pt:): 32 B per group, E4M3 -> f16 exact, scale folded into the row inverse.
- The fp8 x fp8 WMMA path would be exact for weights (bytes as is) - not built yet (speed lever).

| kernel | device | result |
|---|---|---|
| card-ABI GEMV q8/f32, R 1/4/8, accumulate 0/1 (nvidia L3 q_proj) | gfx1151 | 0.99-1.63e-07 |
| store GEMM twins store / store_m128 | gfx1151 | <= 9.4e-06 (bar 1e-5) |
| per-channel (gen_mx_gemv.py pc) | gfx1201 | 1.43 / 1.61e-07 |
| BF16 card-ABI GEMV (gen_card_fp8.py :bf16; GDN in_proj_a/b) | gfx1151 | 1.31 / 1.44e-07 |
