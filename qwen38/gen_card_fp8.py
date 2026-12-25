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
"""cl-nvfp4 M4(b): FP8 PER-TENSOR decode GEMVs with the Quark Qwen3.8 card's OWN launch ABI, so each FP8 tensor's launch
(attention q/k/v/o, GDN in_proj_qkv/z/out_proj in nvidia/Qwen3.8-27B-NVFP4) only changes its kernel name + view types:
  launch(%n_arg, %tokens_arg, %accumulate: i32, %x, %w, %ws, %y)
    x:  'f32' ABI = f32 [tokens, K/32, 32];  'q8' ABI = the card's q8 layout (int8 [tokens, K/32, 32] then f32 [tokens, K/32, 2] = (d, sum))
    w:  E4M3 [N, K] as published;  ws: the tensor's scalar weight_scale (f32, the 4 bytes the launch binds)
    y:  via the card's @g_store_row (accumulate as the card)
One workgroup per (token, R rows); one lane per 32-group (K/32 <= 256). Activation q8 is decoded to f32 in the kernel
(x = q * d), weights fp8 -> f32 (exact), f32 dot, value * weight_scale.
BF16 weights (GDN in_proj_a/b): spec <abi>:<K>:<R>:bf16 -> g_mv_bf16_k{K}_{abi}_r{R}, row = 2K bytes, no scale (%ws unread).
usage: gen_card_fp8.py <card llm.loom> <out.loom> <f32|q8>:<K>:<R>[:bf16]..."""
import re, sys

T = r'''
kernel.def export("{NAME}") @{NAME}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {LANES} : index
  %rpw = index.constant {R} : index
  %rgroups = index.div %n, %rpw : index
  kernel.launch.config workgroups(%tokens, %rgroups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %ws: buffer, %y: buffer) {{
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
  %groups = index.constant {G} : index
  %row_bytes = index.constant {RB} : offset
  %c32_off = index.constant {GB} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %ok = index.cmp ult, %workitem, %groups : index
  %g_last = index.constant {GM1} : index
  %g_c = index.min %workitem, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {GM1})] : index
{XLOAD}
  %cg = index.scale %g, %c32_off : index, offset -> offset
  %part_bytes = index.constant {PB} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{R}x{WAVES}xf32>
  %first = index.cmp eq, %lane, %c0 : index
  scf.for %r = [%c0 to %cR step %c1] {{
    %rb = index.assume %r [range(%r, 0, {RM1})] : index
    %row_v = index.add %row0, %rb : index
    %row = index.assume %row_v [lt(%row_v, %n)] : index
    %cr = index.scale %row, %row_bytes : index, offset -> offset
    %co = index.add %cr, %cg : offset
    %part = scf.if %ok -> (f32) {{
{WLOAD}      %d = vector.dotf<reassoc|contract> %wv, %xv, %zero_f : vector<32xf32>, vector<32xf32>, f32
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
    %rr = index.assume %workitem [range(%workitem, 0, {RM1})] : index
    %t = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
      %bw = index.assume %ww [range(%ww, 0, {WAVES_M1})] : index
      %p = view.load %pv[%rr, %bw] : view<{R}x{WAVES}xf32> -> f32
      %nx = scalar.addf %acc, %p : f32
      scf.yield %nx : f32
    }}
{SCALE}    %orow = index.add %row0, %rr : index
    func.call @g_store_row(%y, %tokens, %n, %tok, %orow, %value, %accumulate) : (buffer, index, index, index, index, f32, i32)
  }}
  kernel.return
}}
'''
XF32 = '''  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{G}x32xf32>
  %xv = scf.if %ok -> (vector<32xf32>) {{
    %v = vector.load %x_view[%tok, %g, %c0] : view<[%tokens]x{G}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}'''
XQ8 = '''  %xq_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{G}x8xi32>
  %xm_k = index.constant {K} : offset
  %xm_off = index.scale %tokens, %xm_k : index, offset -> offset
  %xm_view = buffer.view %x[%xm_off] : buffer -> view<[%tokens]x{G}x2xf32>
  %xv = scf.if %ok -> (vector<32xf32>) {{
    %cw = vector.load %xq_view[%tok, %g, %c0] : view<[%tokens]x{G}x8xi32> -> vector<8xi32>
    %cb = vector.bitcast %cw : vector<8xi32> to vector<32xi8>
    %cf = vector.sitofp %cb : vector<32xi8> to vector<32xf32>
    %mt = vector.load %xm_view[%tok, %g, %c0] : view<[%tokens]x{G}x2xf32> -> vector<2xf32>
    %m0 = vector.extract %mt[0] : vector<2xf32> -> f32
    %m0v = vector.splat %m0 : vector<32xf32>
    %v = vector.mulf %cf, %m0v : vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}'''


WF8 = '''      %qv = buffer.view %w[%co] : buffer -> view<32xi8>
      %raw = vector.load %qv[0] : view<32xi8> -> vector<32xi8>
      %f8 = vector.bitcast %raw : vector<32xi8> to vector<32xf8E4M3>
      %wv = vector.extf %f8 : vector<32xf8E4M3> to vector<32xf32>
'''
WBF = '''      %qv = buffer.view %w[%co] : buffer -> view<32xbf16>
      %raw = vector.load %qv[0] : view<32xbf16> -> vector<32xbf16>
      %wv = vector.extf %raw : vector<32xbf16> to vector<32xf32>
'''
SF8 = '''    %gv = buffer.view %ws[%zero] : buffer -> view<1xf32>
    %gs = view.load %gv[0] : view<1xf32> -> f32
    %value = scalar.mulf %t, %gs : f32
'''
SBF = "    %value = scalar.addf %t, %zero_f : f32\n"   # BF16: no scale; %ws is bound but unread


def kernel(abi, K, R, wt="fp8pt"):
    G = K // 32; assert K % 32 == 0 and G <= 256 and 1 <= R <= 32
    lanes = max(32, (G + 31) // 32 * 32); waves = lanes // 32
    assert wt in ("fp8pt", "bf16"); bf = wt == "bf16"
    name = f"g_mv_{wt}_k{K}_{abi}_r{R}"
    x = (XF32 if abi == "f32" else XQ8).format(G=G, K=K)
    return name, T.format(NAME=name, LANES=lanes, LANES_M1=lanes - 1, WAVES=waves, WAVES_M1=waves - 1, R=R, RM1=R - 1,
                          G=G, GM1=G - 1, K=K, PB=4 * waves * R, XLOAD=x,
                          RB=2 * K if bf else K, GB=64 if bf else 32, WLOAD=WBF if bf else WF8, SCALE=SBF if bf else SF8)


if __name__ == "__main__":
    src, out = open(sys.argv[1]).read(), sys.argv[2]
    helpers = re.search(r"(?ms)^func\.def inline @g_store_row\(.*?^\}\n", src).group(0)
    ks = []
    for spec in sys.argv[3:]:
        f = spec.split(":"); abi, K, R = f[:3]; wt = f[3] if len(f) > 3 else "fp8pt"
        name, k = kernel(abi, int(K), int(R), wt); ks.append(k); print("ok", name)
    open(out, "w").write("target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n" + helpers + "".join(ks))
