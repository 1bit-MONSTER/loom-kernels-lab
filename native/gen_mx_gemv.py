#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""cl-nvfp4 native-format program, M2: decode GEMV for MXFP8 AS PUBLISHED (OCP MX: E4M3 or E5M2 [N, K] + E8M0 [N, K/32]),
generic over K and N; same structure and launch shape as gen_nvpub_gemv.py (the global buffer stays: 1.0 for MX):
  y[t, n] = global * sum_k fp8(W[n, k]) * 2^(e[n, k/32] - 127) * x[t, k]
32 weights of a group: 32 fp8 bytes -> vector.bitcast to f8E4M3 / f8E5M2 -> vector.extf to f32 (exact), times the E8M0
power of two (e = 0 -> 2^-127 as the f32 subnormal 0x00400000; e = 255 -> NaN, as OCP).
usage: gen_mx_gemv.py <out.loom> <e4m3|e5m2> [pc] <K>[r<R>]...   (pc = FP8 per-channel scale [N] in the global buffer)"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_nvpub_gemv as nv  # noqa: E402

HELPER = r'''
func.def inline @mx_e8m0_f32(%b: i8) -> (f32) {{
  %e = scalar.extui %b : i8 to i32
  %c23 = scalar.constant 23 : i32
  %c0 = scalar.constant 0 : i32
  %c255 = scalar.constant 255 : i32
  %sub = scalar.constant 4194304 : i32
  %nan = scalar.constant 2143289344 : i32
  %bits0 = scalar.shli %e, %c23 : i32
  %is0 = scalar.cmpi eq, %e, %c0 : i32
  %is255 = scalar.cmpi eq, %e, %c255 : i32
  %bits1 = scf.select %is0, %sub, %bits0 : i32
  %bits = scf.select %is255, %nan, %bits1 : i32
  %f = scalar.bitcast %bits : i32 to f32
  func.return %f : f32
}}

// 32 MXFP8 weights of one group: 32 fp8 bytes at %co, one E8M0 byte at %so.
func.def inline @mx_values_{FMT}(%codes: buffer, %co: offset, %scales: buffer, %so: offset) -> (vector<32xf32>) {{
  %s_view = buffer.view %scales[%so] : buffer -> view<1xi8>
  %sb = view.load %s_view[0] : view<1xi8> -> i8
  %sf = func.call @mx_e8m0_f32(%sb) : (i8) -> (f32)
  %q_view = buffer.view %codes[%co] : buffer -> view<32xi8>
  %raw = vector.load %q_view[0] : view<32xi8> -> vector<32xi8>
  %f8 = vector.bitcast %raw : vector<32xi8> to vector<32x{T}>
  %f = vector.extf %f8 : vector<32x{T}> to vector<32xf32>
  %sv = vector.splat %sf : vector<32xf32>
  %values = vector.mulf %f, %sv : vector<32xf32>
  func.return %values : vector<32xf32>
}}
'''
TYPES = {"e4m3": "f8E4M3", "e5m2": "f8E5M2"}


def kernel(fmt, K, R=1, per_channel=False):
    """per_channel: the global buffer is [N] f32 (FP8 per-output-channel scale, modelopt / compressed-tensors) read per row;
    FP8 per-TENSOR checkpoints use the plain kernel with every E8M0 byte = 127 (2^0) and the tensor scale as the global."""
    k = nv.kernel(K, R)
    k = k.replace(f"g_mv_nvpub_k{K}_r{R}", f"g_mv_mx{fmt}{'pc' if per_channel else ''}_k{K}_r{R}")
    if per_channel:
        old = ("    %g_view = buffer.view %glob[%zero] : buffer -> view<1xf32>\n    %gs = view.load %g_view[0] : view<1xf32> -> f32\n"
               "    %value = scalar.mulf %t, %gs : f32\n    %orow_v = index.add %row0, %rr : index\n    %orow = index.assume %orow_v [lt(%orow_v, %n)] : index\n")
        new = ("    %orow_v = index.add %row0, %rr : index\n    %orow = index.assume %orow_v [lt(%orow_v, %n)] : index\n"
               "    %g_view = buffer.view %glob[%zero] : buffer -> view<[%n]xf32>\n    %gs = view.load %g_view[%orow] : view<[%n]xf32> -> f32\n"
               "    %value = scalar.mulf %t, %gs : f32\n")
        assert old in k, "per-channel rewrite"
        k = k.replace(old, new)
    k = k.replace(f"%code_row = index.constant {K // 2} : offset", f"%code_row = index.constant {K} : offset")
    k = k.replace(f"%scale_row = index.constant {K // 16} : offset", f"%scale_row = index.constant {K // 32} : offset")
    k = k.replace("%c16_off = index.constant 16 : offset", "%c16_off = index.constant 32 : offset")
    k = k.replace("%c2_off = index.constant 2 : offset", "%c2_off = index.constant 1 : offset")
    k, n = re.subn(r"func\.call @nvp_values\(", f"func.call @mx_values_{fmt}(", k)
    assert n == 1, n
    return k


if __name__ == "__main__":
    out, fmt = sys.argv[1], sys.argv[2]
    pc = sys.argv[3:4] == ["pc"]
    specs = [tuple(int(v) for v in a.split("r")) if "r" in a else (int(a), 1) for a in sys.argv[3 + pc:]]
    body = "target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n"
    body += "\n// cl-nvfp4 native/gen_mx_gemv.py (private loom-kernels)\n" + HELPER.format(FMT=fmt, T=TYPES[fmt])
    body += "".join(kernel(fmt, k, r, pc) for k, r in specs)
    open(out, "w").write(body); print("ok", out, [f"g_mv_mx{fmt}{'pc' if pc else ''}_k{k}_r{r}" for k, r in specs])
