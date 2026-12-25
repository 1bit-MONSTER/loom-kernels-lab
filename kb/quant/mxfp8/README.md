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
# MXFP8, as published (`mxfp8`) - private node (cl-nvfp4, engine#3333)

- Codes E4M3 (or E5M2) one byte per weight + E8M0 per 32 (8.25 bits/weight). Loom's f8E4M3 is OCP FN (0x7F = NaN; probed on device).
- Inkling-2-Mini L20-23 routed experts: E8M0 bytes 113..118; w13 is gate/up INTERLEAVED (HF row 2i = gate i, 2i+1 = up i).
- f16-staged GEMM: extf(fp8) x 2^(e - SREF), SREF per tensor (native/gen_mx_gemm.py choose_sref refuses when not exact; Inkling L20 SREF 109; r8 MoE prefill SREF 111).
- MX formats need no global buffer (2^(SREF-127) is a constant) -> the MoE GEMM launch drops %wg (native/gen_native_moe_gemm.py, 27 Nov).

| kernel | device | result |
|---|---|---|
| GEMV (native/gen_mx_gemv.py) incl. every finite E4M3/E5M2 byte, E8M0 e=0 | gfx1201 / gfx1151 | 3.8e-08..1.7e-07 |
| GEMM rdna3 (E4M3 SREF 109 / E5M2) | gfx1151 | 3.95-5.84e-06 / 4.7-5.5e-06 |
| MoE dn / gu | gfx1151 | 1.34-1.43e-07 / 1.9-6.4e-07 |
| MoE prefill m128i | gfx1151 | gdn 4.4e-04, ggu 3.4e-04 (f16 out) |
| card: Inkling arm A (published MXFP8 L20-23) | gfx1151 | #3158 row vs CPU arbiter eqvA: near-tie 8/8 (stock layout, 27 Nov) |
