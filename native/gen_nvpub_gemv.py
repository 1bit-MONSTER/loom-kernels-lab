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
"""cl-nvfp4 native-format program, M1: decode GEMV for NVFP4 AS PUBLISHED (modelopt / compressed-tensors / Inkling
safetensors layout), generic over K and N:  y[t, n] = global * sum_k W[n, k] x[t, k]
  codes  u8 [N, K/2]  (two E2M1 per byte, low nibble = even k)
  scales u8 [N, K/16] (E4M3 bytes, one per 16 consecutive k)
  global f32 [1]      (a buffer: per-tensor weight_scale_2, or a per-expert amax/denominator the caller selects)
  x      f32 [T, K]; y f32 [T, N]
Structure adapted from the loom-fun cards' f32-activation GEMV (g_mv_bf16_k*_r1; loom-fun programs, Apache-2.0):
one workgroup per (token, output row), one lane per 32-value group of K, subgroup + workgroup reduction.
The 32 weights of a group: 16 code bytes -> doubled E2M1 codebook (-12..12, exact in i8) for low and high nibbles,
vector.interleave -> published order; times UE4M3 (= E4M3 x 0.5, the card's exact helper) per 16. 2 x 0.5 = exact.
usage: gen_nvpub_gemv.py <out.loom> <K>[r<R>]...   (K multiple of 32, K/32 <= 256; R rows per workgroup, N % R == 0)"""
import sys

HELPERS = r'''
func.def inline @nvp_ue4m3_to_f32(%b: i8) -> (f32) {
  %x0 = scalar.extui %b : i8 to i32
  %c127 = scalar.constant 127 : i32
  %c8 = scalar.constant 8 : i32
  %c952 = scalar.constant 952 : i32
  %c20 = scalar.constant 20 : i32
  %zero_f = scalar.constant 0.0 : f32
  %sub_scale = scalar.constant 0.0009765625 : f32
  %x = scalar.andi %x0, %c127 : i32
  %is_sub = scalar.cmpi ult, %x, %c8 : i32
  %is_nan = scalar.cmpi eq, %x0, %c127 : i32
  %man_f = scalar.uitofp %x : i32 to f32
  %sub_v = scalar.mulf %man_f, %sub_scale : f32
  %xb = scalar.addi %x, %c952 : i32
  %n_bits = scalar.shli %xb, %c20 : i32
  %norm_v = scalar.bitcast %n_bits : i32 to f32
  %nz_v = scf.select %is_sub, %sub_v, %norm_v : f32
  %out = scf.select %is_nan, %zero_f, %nz_v : f32
  func.return %out : f32
}

// 32 published-NVFP4 weights of one group: codes at %co (16 bytes), scales at %so (2 bytes), WITHOUT the global.
func.def inline @nvp_values(%codes: buffer, %co: offset, %scales: buffer, %so: offset) -> (vector<32xf32>) {
  %s_view = buffer.view %scales[%so] : buffer -> view<2xi8>
  %b0 = view.load %s_view[0] : view<2xi8> -> i8
  %b1 = view.load %s_view[1] : view<2xi8> -> i8
  %d0 = func.call @nvp_ue4m3_to_f32(%b0) : (i8) -> (f32)
  %d1 = func.call @nvp_ue4m3_to_f32(%b1) : (i8) -> (f32)
  %q_view = buffer.view %codes[%co] : buffer -> view<16xi8>
  %payload = vector.load %q_view[0] : view<16xi8> -> vector<16xi8>
  %mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %lower = vector.andi %payload, %mask : vector<16xi8>
  %shifted = vector.shrui %payload, %four : vector<16xi8>
  %upper = vector.andi %shifted, %mask : vector<16xi8>
  %k0 = scalar.constant 0 : i8
  %k1 = scalar.constant 1 : i8
  %k2 = scalar.constant 2 : i8
  %k3 = scalar.constant 3 : i8
  %k4 = scalar.constant 4 : i8
  %k5 = scalar.constant 6 : i8
  %k6 = scalar.constant 8 : i8
  %k7 = scalar.constant 12 : i8
  %k9 = scalar.constant -1 : i8
  %k10 = scalar.constant -2 : i8
  %k11 = scalar.constant -3 : i8
  %k12 = scalar.constant -4 : i8
  %k13 = scalar.constant -6 : i8
  %k14 = scalar.constant -8 : i8
  %k15 = scalar.constant -12 : i8
  %codebook = vector.from_elements %k0, %k1, %k2, %k3, %k4, %k5, %k6, %k7, %k0, %k9, %k10, %k11, %k12, %k13, %k14, %k15 : vector<16xi8>
  %lo_c = vector.table.lookup %codebook[%lower] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %hi_c = vector.table.lookup %codebook[%upper] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %ordered = vector.interleave<0> %lo_c, %hi_c : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  %f = vector.sitofp %ordered : vector<32xi8> to vector<32xf32>
  %f0 = vector.slice %f[0] : vector<32xf32> -> vector<16xf32>
  %f1 = vector.slice %f[16] : vector<32xf32> -> vector<16xf32>
  %d0v = vector.splat %d0 : vector<16xf32>
  %d1v = vector.splat %d1 : vector<16xf32>
  %v0 = vector.mulf %f0, %d0v : vector<16xf32>
  %v1 = vector.mulf %f1, %d1v : vector<16xf32>
  %values = vector.concat<0> %v0, %v1 : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  func.return %values : vector<32xf32>
}
'''

KERNEL = r'''
kernel.def export("g_mv_nvpub_k{K}_r{R}") @g_mv_nvpub_k{K}_r{R}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {LANES} : index
  %rpw = index.constant {R} : index
  %rgroups = index.div %n, %rpw : index
  kernel.launch.config workgroups(%tokens, %rgroups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %x: buffer, %codes: buffer, %scales: buffer, %glob: buffer, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 1048576), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %rg_id = kernel.workgroup.id<y> : index
  %cR = index.constant {R} : index
  %row0 = index.mul %rg_id, %cR : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {LANES_M1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {WAVES_M1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cW = index.constant {WAVES} : index
  %groups = index.constant {GROUPS} : index
  %code_row = index.constant {CODE_ROW} : offset
  %scale_row = index.constant {SCALE_ROW} : offset
  %c16_off = index.constant 16 : offset
  %c2_off = index.constant 2 : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{GROUPS}x32xf32>
  %ok = index.cmp ult, %workitem, %groups : index
  %g_last = index.constant {GROUPS_M1} : index
  %g_c = index.min %workitem, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {GROUPS_M1})] : index
  %xv = scf.if %ok -> (vector<32xf32>) {{
    %v = vector.load %x_view[%tok, %g, %c0] : view<[%tokens]x{GROUPS}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %cg = index.scale %g, %c16_off : index, offset -> offset
  %sg = index.scale %g, %c2_off : index, offset -> offset
  %part_bytes = index.constant {PART_BYTES} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{R}x{WAVES}xf32>
  %first = index.cmp eq, %lane, %c0 : index
  scf.for %r = [%c0 to %cR step %c1] {{
    %rb = index.assume %r [range(%r, 0, {R_M1})] : index
    %row_v = index.add %row0, %rb : index
    %row = index.assume %row_v [lt(%row_v, %n)] : index
    %cr = index.scale %row, %code_row : index, offset -> offset
    %co = index.add %cr, %cg : offset
    %sr = index.scale %row, %scale_row : index, offset -> offset
    %so = index.add %sr, %sg : offset
    %part = scf.if %ok -> (f32) {{
      %wv = func.call @nvp_values(%codes, %co, %scales, %so) : (buffer, offset, buffer, offset) -> (vector<32xf32>)
      %d = vector.dotf<reassoc|contract> %wv, %xv, %zero_f : vector<32xf32>, vector<32xf32>, f32
      scf.yield %d : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    %s = kernel.subgroup.reduce<addf> %part : f32
    scf.if %first {{
      view.store %s, %pv[%rb, %wave] : f32, view<{R}x{WAVES}xf32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %in_r = index.cmp ult, %workitem, %cR : index
  scf.if %in_r {{
    %rr = index.assume %workitem [range(%workitem, 0, {R_M1})] : index
    %t = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
      %bw = index.assume %ww [range(%ww, 0, {WAVES_M1})] : index
      %p = view.load %pv[%rr, %bw] : view<{R}x{WAVES}xf32> -> f32
      %nx = scalar.addf %acc, %p : f32
      scf.yield %nx : f32
    }}
    %g_view = buffer.view %glob[%zero] : buffer -> view<1xf32>
    %gs = view.load %g_view[0] : view<1xf32> -> f32
    %value = scalar.mulf %t, %gs : f32
    %orow_v = index.add %row0, %rr : index
    %orow = index.assume %orow_v [lt(%orow_v, %n)] : index
    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x[%n]xf32>
    view.store %value, %y_view[%tok, %orow] : f32, view<[%tokens]x[%n]xf32>
  }}
  kernel.return
}}
'''


def kernel(K, R=1):
    """K/32 <= 256: one lane per 32-value group. K/32 > 256 (e.g. a 17408-wide down_proj): 256 lanes stride over the
    groups, each lane accumulating its groups' dot products before the reduction (x reloaded per row; it stays cached)."""
    assert K % 32 == 0 and 1 <= R <= 32, (K, R)
    groups = K // 32
    if groups > 256:
        return big_kernel(K, R)
    lanes = max(32, (groups + 31) // 32 * 32); waves = lanes // 32
    assert R <= lanes
    return KERNEL.format(K=K, R=R, R_M1=R - 1, LANES=lanes, LANES_M1=lanes - 1, WAVES=waves, WAVES_M1=waves - 1, GROUPS=groups,
                         GROUPS_M1=groups - 1, CODE_ROW=K // 2, SCALE_ROW=K // 16, PART_BYTES=4 * waves * R)



def big_kernel(K, R):
    k = kernel_small_shape(K, R)
    # per-row part: loop the lane over groups g = workitem, workitem + 256, ... instead of one group per lane
    old = k[k.index("    %part = scf.if %ok -> (f32) {"):k.index("    %s = kernel.subgroup.reduce<addf> %part : f32")]
    new = ("""    %gstep = index.constant 256 : index
    %part = scf.for %gg = [%workitem to %groups step %gstep](%pacc = %zero_f : f32) -> (f32) {
      %gq = index.assume %gg [range(%gg, 0, {GM1})] : index
      %cgq = index.scale %gq, %c16_off : index, offset -> offset
      %coq = index.add %cr, %cgq : offset
      %sgq = index.scale %gq, %c2_off : index, offset -> offset
      %soq = index.add %sr, %sgq : offset
      %xq = vector.load %x_view[%tok, %gq, %c0] : view<[%tokens]x{G}x32xf32> -> vector<32xf32>
      %wq = func.call @nvp_values(%codes, %coq, %scales, %soq) : (buffer, offset, buffer, offset) -> (vector<32xf32>)
      %dq = vector.dotf<reassoc|contract> %wq, %xq, %zero_f : vector<32xf32>, vector<32xf32>, f32
      %pn = scalar.addf %pacc, %dq : f32
      scf.yield %pn : f32
    }
""").replace("{GM1}", str(K // 32 - 1)).replace("{G}", str(K // 32))
    k = k.replace(old, new)
    # the one-group-per-lane x load and its group index are not used any more
    a = k.index("  %ok = index.cmp ult, %workitem, %groups : index"); b = k.index("  %cg = index.scale %g, %c16_off")
    k = k[:a] + k[b:]
    k = k.replace("  %cg = index.scale %g, %c16_off : index, offset -> offset\n  %sg = index.scale %g, %c2_off : index, offset -> offset\n", "")
    k = k.replace("    %co = index.add %cr, %cg : offset\n", "").replace("    %so = index.add %sr, %sg : offset\n", "")
    assert "%g," not in k and "%ok" not in k and "%xv" not in k, "big-K rewrite left one-group-per-lane code"
    return k


def kernel_small_shape(K, R):
    """The template at 256 lanes (8 waves) with K's own constants, before the big-K body rewrite."""
    groups = K // 32; lanes, waves = 256, 8
    return KERNEL.format(K=K, R=R, R_M1=R - 1, LANES=lanes, LANES_M1=lanes - 1, WAVES=waves, WAVES_M1=waves - 1, GROUPS=groups,
                         GROUPS_M1=groups - 1, CODE_ROW=K // 2, SCALE_ROW=K // 16, PART_BYTES=4 * waves * R)


if __name__ == "__main__":
    out, specs = sys.argv[1], [tuple(int(v) for v in a.split("r")) if "r" in a else (int(a), 1) for a in sys.argv[2:]]
    body = "target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n"
    body += "\n// cl-nvfp4 native/gen_nvpub_gemv.py (private loom-kernels)\n" + HELPERS + "".join(kernel(k, r) for k, r in specs)
    open(out, "w").write(body); print("ok", out, ["g_mv_nvpub_k%d_r%d" % kr for kr in specs])
