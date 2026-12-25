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
"""cl-nvfp4 native program M4(b): NVFP4-as-published (modelopt) twins of the loom-fun Quark-MXFP4 Qwen3.8-27B card's decode
kernels (loom-fun programs, MIT). The card's MXFP4 codes already use the published-NVFP4 code layout (pairs, doubled E2M1
codebook, vector.interleave); only the scales differ: NVFP4 has 2 E4M3 bytes per 32-group (one per 16) + a per-tensor global.
Step 1 (this file): the f32-values GEMVs (@g_mxfp4s_values callers): scale row bytes K/32 -> K/16, scale step 1 -> 2 bytes,
helper -> @nvf_values (two UE4M3 = E4M3 x 0.5, matching the doubled codebook), value x global (%wg, f32 [1]) before the store.
FP8 per-tensor GEMM twins: name 'fp8pt:g_gemm_mxfp4s_store*' -> g_gemm_fp8pt_store* (fp8_gemm_twin).
usage: gen_nvfp4_from_mxfp4s.py <card llm.loom> <out.loom> <g_mv_mxfp4s_* kernel | fp8pt:g_gemm_mxfp4s_*>..."""
import os, re, sys

HELPER = r'''
func.def inline @nvf_ue4m3_to_f32(%b: i8) -> (f32) {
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

func.def inline @nvf_values(%w: buffer, %ws: buffer, %origin: offset, %scale_origin: offset, %group: index) -> (vector<32xf32>) {
  %s_view = buffer.view %ws[%scale_origin] : buffer -> view<2xi8>
  %b0 = view.load %s_view[0] : view<2xi8> -> i8
  %b1 = view.load %s_view[1] : view<2xi8> -> i8
  %d0 = func.call @nvf_ue4m3_to_f32(%b0) : (i8) -> (f32)
  %d1 = func.call @nvf_ue4m3_to_f32(%b1) : (i8) -> (f32)
  %code_view = buffer.view %w[%origin] : buffer -> view<16xi8>
  %payload = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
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
  %lo_codes = vector.table.lookup %codebook[%lower] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %hi_codes = vector.table.lookup %codebook[%upper] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %lo = vector.sitofp %lo_codes : vector<16xi8> to vector<16xf32>
  %hi = vector.sitofp %hi_codes : vector<16xi8> to vector<16xf32>
  %codes = vector.interleave<0> %lo, %hi : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  %c0v = vector.slice %codes[0] : vector<32xf32> -> vector<16xf32>
  %c1v = vector.slice %codes[16] : vector<32xf32> -> vector<16xf32>
  %d0v = vector.splat %d0 : vector<16xf32>
  %d1v = vector.splat %d1 : vector<16xf32>
  %v0 = vector.mulf %c0v, %d0v : vector<16xf32>
  %v1 = vector.mulf %c1v, %d1v : vector<16xf32>
  %values = vector.concat<0> %v0, %v1 : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  func.return %values : vector<32xf32>
}
'''

ICODES = r'''
// 32 NVFP4 integer codes (doubled E2M1, published order) + the two UE4M3 scales of their 16-value halves.
func.def inline @nvf_icodes(%w: buffer, %ws: buffer, %origin: offset, %scale_origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %s_view = buffer.view %ws[%scale_origin] : buffer -> view<2xi8>
  %b0 = view.load %s_view[0] : view<2xi8> -> i8
  %b1 = view.load %s_view[1] : view<2xi8> -> i8
  %d0 = func.call @nvf_ue4m3_to_f32(%b0) : (i8) -> (f32)
  %d1 = func.call @nvf_ue4m3_to_f32(%b1) : (i8) -> (f32)
  %q_view = buffer.view %w[%origin] : buffer -> view<16xi8>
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
  %lo_codes = vector.table.lookup %codebook[%lower] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %hi_codes = vector.table.lookup %codebook[%upper] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %codes = vector.interleave<0> %lo_codes, %hi_codes : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  func.return %codes, %d0, %d1 : vector<32xi8>, f32, f32
}
'''


def icodes_twin(text, name):
    """q8-activation GEMVs (@g_mxfp4s_icodes callers): the 8-slice dot4i chain per 32-group splits at slice 4 (the
    accumulator restarts) and each chain's scale step becomes da * (d0 * lo + d1 * hi)."""
    new, k = values_twin(text, name, icodes=True)
    n = {}
    k, n["if"] = re.subn(r"(?m)^(?P<i> +)%(?P<wq>wq\w*), %(?P<sc>sc\w*) = scf\.if %ok -> \(vector<32xi8>, f32\) \{\n"
                         r"(?P=i)  %v, %a = func\.call @g_mxfp4s_icodes\((?P<args>[^)]*)\) : \(buffer, buffer, offset, offset, index\) -> \(vector<32xi8>, f32\)\n"
                         r"(?P=i)  scf\.yield %v, %a : vector<32xi8>, f32\n"
                         r"(?P=i)\} else \{\n(?P=i)  scf\.yield %zero32i8, %zero_f : vector<32xi8>, f32\n(?P=i)\}\n",
                         lambda mm: (f"{mm['i']}%{mm['wq']}, %{mm['sc']}, %{mm['sc']}b = scf.if %ok -> (vector<32xi8>, f32, f32) {{\n"
                                     f"{mm['i']}  %v, %a, %ab = func.call @nvf_icodes({mm['args']}) : (buffer, buffer, offset, offset, index) -> (vector<32xi8>, f32, f32)\n"
                                     f"{mm['i']}  scf.yield %v, %a, %ab : vector<32xi8>, f32, f32\n"
                                     f"{mm['i']}}} else {{\n{mm['i']}  scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32\n{mm['i']}}}\n"), k)
    # chain restart at slice 4: %ac<t>_4_<r> takes %zero1i instead of %ac<t>_3_<r>
    k, n["split"] = re.subn(r"(%ac(\w+?)_4_(\w+) = vector\.dot4i<s8s8> [^\n]*?, )%ac\2_3_\3( : vector<4xi8>, vector<4xi8>, vector<1xi32>)", r"\1%zero1i\4", k)
    # scale step: pa = (sc * da) * f(ac7)  ->  pa = da * (sc * f(ac3) + scb * f(ac7))
    def step(mm):
        i, v, ac, sc, da = mm["i"], mm["v"], mm["ac"], mm["sc"], mm["da"]
        lo = re.sub(r"_7_", "_3_", ac, count=1)
        return (f"{i}%ie{v} = vector.extract %{ac}[0] : vector<1xi32> -> i32\n"
                f"{i}%df{v} = scalar.sitofp %ie{v} : i32 to f32\n"
                f"{i}%ielo{v} = vector.extract %{lo}[0] : vector<1xi32> -> i32\n"
                f"{i}%dflo{v} = scalar.sitofp %ielo{v} : i32 to f32\n"
                f"{i}%wlo{v} = scalar.mulf %{sc}, %dflo{v} : f32\n"
                f"{i}%whi{v} = scalar.mulf %{sc}b, %df{v} : f32\n"
                f"{i}%wsum{v} = scalar.addf %wlo{v}, %whi{v} : f32\n"
                f"{i}%pa{v} = scalar.mulf %wsum{v}, %{da} : f32\n")
    # the chain's own name is read from the extract (consumers are %ie<row>_<tok>, chains %ac<tok>_7_<row>)
    k, n["step"] = re.subn(r"(?m)^(?P<i> +)%ie(?P<v>\d+_\d+) = vector\.extract %(?P<ac>ac\w+?_7_\w+)\[0\] : vector<1xi32> -> i32\n"
                           r"(?P=i)%df(?P=v) = scalar\.sitofp %ie(?P=v) : i32 to f32\n"
                           r"(?P=i)%wd(?P=v) = scalar\.mulf %(?P<sc>sc\w+), %(?P<da>da\w+) : f32\n"
                           r"(?P=i)%pa(?P=v) = scalar\.mulf %wd(?P=v), %df(?P=v) : f32\n", step, k)
    assert n["if"] >= 1 and n["split"] == n["step"] and n["step"] >= 1, (name, n)
    assert "@g_mxfp4s_icodes" not in k and not re.search(r"%wd\d+_\d+ = ", k), (name, "unconverted chain")
    return new, k


def gemm_twin(text, name):
    """Prefill GEMMs (g_gemm_mxfp4s_store*): the staged values come from @g_mxfp4s_values with a scale offset
    (row * blocks + block) * 1 byte -> 2 bytes (two E4M3 per 32-group); the global folds into the per-row inverse."""
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.(?:def|decl)\b|\Z)', text)
    assert m, name
    k = m.group(0); new = name.replace("_mxfp4s_", "_nvfp4p_", 1)
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    n = {}
    k, n["sig"] = re.subn(r"%ws: buffer, %y: buffer\)", "%ws: buffer, %wg: buffer, %y: buffer)", k)
    k, n["sone"] = re.subn(r"(%\w+_sone) = index\.constant 1 : offset", r"\1 = index.constant 2 : offset", k)
    k, n["call"] = re.subn(r"func\.call @g_mxfp4s_values\(", "func.call @nvf_values(", k)
    k, n["inv"] = re.subn(r"(?P<i> +)%inverse16 = vector\.splat %inverse : vector<16xf32>\n",
                          lambda mm: (f"{mm['i']}%nvf_gz = index.constant 0 : offset\n{mm['i']}%nvf_gv = buffer.view %wg[%nvf_gz] : buffer -> view<1xf32>\n"
                                      f"{mm['i']}%nvf_gs = view.load %nvf_gv[0] : view<1xf32> -> f32\n{mm['i']}%inverse_g = scalar.mulf %inverse, %nvf_gs : f32\n"
                                      f"{mm['i']}%inverse16 = vector.splat %inverse_g : vector<16xf32>\n"), k)
    assert n["sig"] == 1 and n["sone"] >= 1 and n["sone"] == n["call"] and n["inv"] == 1, (name, n)
    assert "g_mxfp4s_" not in k.replace(new, ""), name
    return new, k


def swiglu_twin(text, name):
    """Fused gate+up SwiGLU prefill GEMM, f16 staging, from the card's g_gemm_q4_0_swiglu* (the card's only SwiGLU GEMM
    besides the fp8 one, which cannot carry NVFP4 exactly). Gate and up are separate published tensors with their OWN
    global: launch %w, %w2 (codes), %ws, %w2s (E4M3 scales), %wg (f32 [2] = gate, up global); the epilogue applies them
    after the per-row inverse, before SwiGLU."""
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.(?:def|decl)\b|\Z)', text)
    assert m, name
    k = m.group(0); new = name.replace("_q4_0_", "_nvfp4p_", 1)
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    n = {}
    k, n["sig"] = re.subn(r"%w: buffer, %w2: buffer, %y: buffer\)", "%w: buffer, %w2: buffer, %ws: buffer, %w2s: buffer, %wg: buffer, %y: buffer)", k)
    k, n["bb"] = re.subn(r"%block_bytes = index\.constant 18 : offset", "%block_bytes = index.constant 16 : offset", k)
    def ld(mm):
        i, p, buf = mm["i"], mm["p"], mm["buf"]
        sbuf = "%ws" if buf == "%w" else "%w2s"
        return (f"{i}%{p}_sidx = index.madd %bounded_w_out_row, %blocks, %{p}_block : index\n"
                f"{i}%{p}_s2 = index.constant 2 : offset\n{i}%{p}_so = index.scale %{p}_sidx, %{p}_s2 : index, offset -> offset\n"
                f"{i}%{p}_all = func.call @nvf_values({buf}, {sbuf}, %{p}_block_origin, %{p}_so, %{p}_group) : (buffer, buffer, offset, offset, index) -> (vector<32xf32>)\n")
    k, n["ld"] = re.subn(r"(?m)^(?P<i> +)%(?P<p>\w+)_all = func\.call @g_q4_0_values\((?P<buf>%w2?), %(?P=p)_block_origin, %(?P=p)_group\) : \(buffer, offset, index\) -> \(vector<32xf32>\)\n", ld, k)
    k, n["glob"] = re.subn(r"(?m)^(?P<i> +)%inv_frag = (?P<rhs>vector\.fragment\.load<result> %inv_view[^\n]+)\n",
                           lambda mm: (f"{mm['i']}%inv_frag = {mm['rhs']}\n{mm['i']}%nvf_gz = index.constant 0 : offset\n"
                                       f"{mm['i']}%nvf_gv = buffer.view %wg[%nvf_gz] : buffer -> view<2xf32>\n"
                                       f"{mm['i']}%nvf_gg = view.load %nvf_gv[0] : view<2xf32> -> f32\n{mm['i']}%nvf_gu = view.load %nvf_gv[1] : view<2xf32> -> f32\n"
                                       f"{mm['i']}%nvf_gg8 = vector.splat %nvf_gg : vector<8xf32>\n{mm['i']}%nvf_gu8 = vector.splat %nvf_gu : vector<8xf32>\n"), k)
    k, n["g"] = re.subn(r"(?m)^(?P<i> +)%(?P<v>[gu]\d+) = vector\.mulf %(?P=v)_raw, %inv_frag : vector<8xf32>$",
                        lambda mm: (f"{mm['i']}%{mm['v']}_i = vector.mulf %{mm['v']}_raw, %inv_frag : vector<8xf32>\n"
                                    f"{mm['i']}%{mm['v']} = vector.mulf %{mm['v']}_i, %nvf_{'gg8' if mm['v'][0] == 'g' else 'gu8'} : vector<8xf32>"), k)
    assert n["sig"] == 1 and n["bb"] == 1 and n["ld"] >= 2 and n["glob"] == 1 and n["g"] >= 2, (name, n)
    assert "@g_q4_0_" not in k.replace(new, ""), name
    return new, k


def values_twin(text, name, icodes=False):
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.(?:def|decl)\b|\Z)', text)
    assert m, name
    k = m.group(0); K = int(re.search(r"_k(\d+)", name).group(1))
    new = name.replace("_mxfp4s_", "_nvfp4p_", 1)
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    n = {}
    k, n["sig"] = re.subn(r"%ws: buffer, %y: buffer\)", "%ws: buffer, %wg: buffer, %y: buffer)", k)
    k, n["srow"] = re.subn(rf"%srow_bytes = index\.constant {K // 32} : offset", f"%srow_bytes = index.constant {K // 16} : offset", k)
    k, n["step"] = re.subn(r"%one_byte = index\.constant 1 : offset", "%one_byte = index.constant 2 : offset", k)
    k, n["call"] = re.subn(r"func\.call @g_mxfp4s_values\(", "func.call @nvf_values(", k)
    if icodes:
        n["call"] = max(n["call"], k.count("@g_mxfp4s_icodes"))
    k, n["glob"] = re.subn(r"(?m)^(?P<i> +)func\.call @g_store_row\(%y, (?P<a>[^)]*?), %value, ",
                           lambda mm: (f"{mm['i']}%nvf_gz = index.constant 0 : offset\n{mm['i']}%nvf_gv = buffer.view %wg[%nvf_gz] : buffer -> view<1xf32>\n"
                                       f"{mm['i']}%nvf_gs = view.load %nvf_gv[0] : view<1xf32> -> f32\n{mm['i']}%value_g = scalar.mulf %value, %nvf_gs : f32\n"
                                       f"{mm['i']}func.call @g_store_row(%y, {mm['a']}, %value_g, "), k)
    assert n["sig"] == 1 and n["srow"] >= 1 and n["step"] >= 1 and n["call"] >= 1 and n["glob"] >= 1, (name, n)
    if not icodes:
        assert "g_mxfp4s_" not in k.replace(new, ""), name
    return new, k



FP8PT_HELPER = r'''
func.def inline @fp8pt_values(%w: buffer, %ws: buffer, %origin: offset, %scale_origin: offset, %group: index) -> (vector<32xf32>) {
  %fv = buffer.view %w[%origin] : buffer -> view<32xi8>
  %raw = vector.load %fv[0] : view<32xi8> -> vector<32xi8>
  %f8 = vector.bitcast %raw : vector<32xi8> to vector<32xf8E4M3>
  %values = vector.extf %f8 : vector<32xf8E4M3> to vector<32xf32>
  func.return %values : vector<32xf32>
}
'''


def fp8_gemm_twin(text, name):
    """FP8 PER-TENSOR (nvidia attention + GDN projections) twins of the prefill GEMMs (g_gemm_mxfp4s_store*), same launch
    ABI (%ws = the tensor's scalar weight_scale, f32): codes are 32 E4M3 bytes per 32-group as published (block 16 -> 32
    bytes), staged to f16 exactly (E4M3 fits f16), and the weight_scale folds into the per-row inverse like NVFP4's global."""
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.(?:def|decl)\b|\Z)', text)
    assert m, name
    k = m.group(0); new = name.replace("_mxfp4s_", "_fp8pt_", 1)
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    n = {}
    k, n["bb"] = re.subn(r"%block_bytes = index\.constant 16 : offset", "%block_bytes = index.constant 32 : offset", k)
    k, n["call"] = re.subn(r"func\.call @g_mxfp4s_values\(", "func.call @fp8pt_values(", k)
    k, n["inv"] = re.subn(r"(?P<i> +)%inverse16 = vector\.splat %inverse : vector<16xf32>\n",
                          lambda mm: (f"{mm['i']}%f8_gz = index.constant 0 : offset\n{mm['i']}%f8_gv = buffer.view %ws[%f8_gz] : buffer -> view<1xf32>\n"
                                      f"{mm['i']}%f8_gs = view.load %f8_gv[0] : view<1xf32> -> f32\n{mm['i']}%inverse_g = scalar.mulf %inverse, %f8_gs : f32\n"
                                      f"{mm['i']}%inverse16 = vector.splat %inverse_g : vector<16xf32>\n"), k)
    assert n["bb"] == 1 and n["call"] >= 1 and n["inv"] == 1, (name, n)
    assert "g_mxfp4s_" not in k.replace(new, ""), name
    return new, k


def head_twin(text, name):
    """NVFP4-as-published VERIFIED head (nvidia lm_head: U8 [V, K/2] + E4M3 [V, K/16] + scalar weight_scale_2) from the
    card's q8_0 head kernels (g_head_mv_*: vocab chunks over prepared Q8_0 splits '#vN', %chunk0_arg = the split's first
    chunk). The twin reads the FULL published tensors at the GLOBAL row (every split launch binds the same three views),
    helper @g_q8_0_icodes -> @nvf_icodes (two UE4M3 halves), dot4i chain split at slice 4, pa = da * g * (d0*lo + d1*hi).
    Launch: + %ws (scales) and %wg (global f32 [1]) after %w."""
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.(?:def|decl)\b|\Z)', text)
    assert m, name
    k = m.group(0); new = name.replace("g_head_mv_", "g_head_nv_", 1)
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    n = {}
    # proposal heads (_p40_: Q4_0 '#pN' splits over the vocab PREFIX rows 0..65811 = the same rows of the full tensor):
    # normalise to the q8_0 kernel shape first (helper with min -> without; pq = (df*sc - xs*mn) -> wd/pa form)
    if "@g_q4_0_icodes" in k:
        k, n["q4if"] = re.subn(r"(?m)^(?P<i> +)%(?P<wq>wq\w*), %(?P<sc>sc\w*), %mn\w* = scf\.if %(?P<c>\w+) -> \(vector<32xi8>, f32, f32\) \{\n"
                               r"(?P=i)  %v, %a, %b = func\.call @g_q4_0_icodes\(%w, %o, %within\) : \(buffer, offset, index\) -> \(vector<32xi8>, f32, f32\)\n"
                               r"(?P=i)  scf\.yield %v, %a, %b : vector<32xi8>, f32, f32\n"
                               r"(?P=i)\} else \{\n(?P=i)  scf\.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32\n(?P=i)\}\n",
                               lambda mm: (f"{mm['i']}%{mm['wq']}, %{mm['sc']} = scf.if %{mm['c']} -> (vector<32xi8>, f32) {{\n"
                                           f"{mm['i']}  %v, %a = func.call @g_q8_0_icodes(%w, %o, %within) : (buffer, offset, index) -> (vector<32xi8>, f32)\n"
                                           f"{mm['i']}  scf.yield %v, %a : vector<32xi8>, f32\n"
                                           f"{mm['i']}}} else {{\n{mm['i']}  scf.yield %zero32i8, %zero_f : vector<32xi8>, f32\n{mm['i']}}}\n"), k)
        k, n["q4step"] = re.subn(r"(?m)^(?P<i> +)%pd(?P<v>\d+_\d+) = scalar\.mulf %df(?P=v), %(?P<sc>sc\w+) : f32\n"
                                 r"(?P=i)%pm(?P=v) = scalar\.mulf %xs\w+, %mn\w+ : f32\n"
                                 r"(?P=i)%pq(?P=v) = scalar\.subf %pd(?P=v), %pm(?P=v) : f32\n"
                                 r"(?P=i)%(?P<pa>pa\w+) = scalar\.mulf %pq(?P=v), %(?P<da>da\w+) : f32\n",
                                 lambda mm: (f"{mm['i']}%wd{mm['v']} = scalar.mulf %{mm['sc']}, %{mm['da']} : f32\n"
                                             f"{mm['i']}%{mm['pa']} = scalar.mulf %wd{mm['v']}, %df{mm['v']} : f32\n"), k)
        assert n["q4if"] >= 1 and n["q4step"] >= 1 and "@g_q4_0_icodes" not in k, (name, n)
        k, n["q4rb"] = re.subn(r"%row_bytes = index\.constant 2880 : offset", "%row_bytes = index.constant 5440 : offset", k)
        k, n["q4bb"] = re.subn(r"%block_bytes = index\.constant 18 : offset", "%block_bytes = index.constant 34 : offset", k)
    k, n["sig"] = re.subn(r"%w: buffer, %partials: buffer", "%w: buffer, %ws: buffer, %wg: buffer, %partials: buffer", k)
    K = 5120
    k, n["rb"] = re.subn(r"%row_bytes = index\.constant 5440 : offset", f"%row_bytes = index.constant {K // 2} : offset\n  %srow_bytes = index.constant {K // 16} : offset\n  %sblk_bytes = index.constant 2 : offset", k)
    k, n["bb"] = re.subn(r"%block_bytes = index\.constant 34 : offset", "%block_bytes = index.constant 16 : offset", k)
    k, n["ba"] = re.subn(r"(?m)^(?P<i> +)%ba = index\.scale %blk, %block_bytes : index, offset -> offset\n",
                         lambda mm: (f"{mm['i']}%ba = index.scale %blk, %block_bytes : index, offset -> offset\n"
                                     f"{mm['i']}%sba = index.scale %blk, %sblk_bytes : index, offset -> offset\n"
                                     f"{mm['i']}%hg_z = index.constant 0 : offset\n{mm['i']}%hg_v = buffer.view %wg[%hg_z] : buffer -> view<1xf32>\n"
                                     f"{mm['i']}%hg = view.load %hg_v[0] : view<1xf32> -> f32\n"), k)
    k, n["ro"] = re.subn(r"(?m)^(?P<i> +)%ro = index\.scale %row_loc, %row_bytes : index, offset -> offset\n",
                         lambda mm: (f"{mm['i']}%ro = index.scale %row_c, %row_bytes : index, offset -> offset\n"
                                     f"{mm['i']}%sro = index.scale %row_c, %srow_bytes : index, offset -> offset\n"
                                     f"{mm['i']}%so = index.add %sro, %sba : offset\n"), k)
    k, n["if"] = re.subn(r"(?m)^(?P<i> +)%(?P<wq>wq\w*), %(?P<sc>sc\w*) = scf\.if %(?P<c>\w+) -> \(vector<32xi8>, f32\) \{\n"
                         r"(?P=i)  %v, %a = func\.call @g_q8_0_icodes\(%w, %o, %within\) : \(buffer, offset, index\) -> \(vector<32xi8>, f32\)\n"
                         r"(?P=i)  scf\.yield %v, %a : vector<32xi8>, f32\n"
                         r"(?P=i)\} else \{\n(?P=i)  scf\.yield %zero32i8, %zero_f : vector<32xi8>, f32\n(?P=i)\}\n",
                         lambda mm: (f"{mm['i']}%{mm['wq']}, %{mm['sc']}, %{mm['sc']}b = scf.if %{mm['c']} -> (vector<32xi8>, f32, f32) {{\n"
                                     f"{mm['i']}  %v, %a, %ab = func.call @nvf_icodes(%w, %ws, %o, %so, %within) : (buffer, buffer, offset, offset, index) -> (vector<32xi8>, f32, f32)\n"
                                     f"{mm['i']}  scf.yield %v, %a, %ab : vector<32xi8>, f32, f32\n"
                                     f"{mm['i']}}} else {{\n{mm['i']}  scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32\n{mm['i']}}}\n"), k)
    k, n["split"] = re.subn(r"(%ac(\w+?)_4_(\w+) = vector\.dot4i<s8s8> [^\n]*?, )%ac\2_3_\3( : vector<4xi8>, vector<4xi8>, vector<1xi32>)", r"\1%zero1i\4", k)
    def step(mm):
        i, v, ac, sc, da, pa = mm["i"], mm["v"], mm["ac"], mm["sc"], mm["da"], mm["pa"]
        lo = re.sub(r"_7_", "_3_", ac, count=1)
        return (f"{i}%ie{v} = vector.extract %{ac}[0] : vector<1xi32> -> i32\n"
                f"{i}%df{v} = scalar.sitofp %ie{v} : i32 to f32\n"
                f"{i}%ielo{v} = vector.extract %{lo}[0] : vector<1xi32> -> i32\n"
                f"{i}%dflo{v} = scalar.sitofp %ielo{v} : i32 to f32\n"
                f"{i}%wlo{v} = scalar.mulf %{sc}, %dflo{v} : f32\n"
                f"{i}%whi{v} = scalar.mulf %{sc}b, %df{v} : f32\n"
                f"{i}%wsum{v} = scalar.addf %wlo{v}, %whi{v} : f32\n"
                f"{i}%dag{v} = scalar.mulf %{da}, %hg : f32\n"
                f"{i}%{pa} = scalar.mulf %wsum{v}, %dag{v} : f32\n")
    k, n["step"] = re.subn(r"(?m)^(?P<i> +)%ie(?P<v>\d+_\d+) = vector\.extract %(?P<ac>ac\w+?_7_\w+)\[0\] : vector<1xi32> -> i32\n"
                           r"(?P=i)%df(?P=v) = scalar\.sitofp %ie(?P=v) : i32 to f32\n"
                           r"(?P=i)%wd(?P=v) = scalar\.mulf %(?P<sc>sc\w+), %(?P<da>da\w+) : f32\n"
                           r"(?P=i)%(?P<pa>pa\w+) = scalar\.mulf %wd(?P=v), %df(?P=v) : f32\n", step, k)
    assert all(n[x] == 1 for x in ("sig", "rb", "bb", "ba", "ro")) and n["if"] >= 1 and n["split"] == n["step"] >= 1, (name, n)
    assert "@g_q8_0_icodes" not in k and "%row_loc, %row_bytes" not in k and not re.search(r"%wd\d+_\d+ = ", k), (name, n)
    return new, k

if __name__ == "__main__":
    src, out = open(sys.argv[1]).read(), sys.argv[2]
    ks = []
    for nm in sys.argv[3:]:
        if nm.startswith("g_head_mv_"):
            new, k = head_twin(src, nm)
        elif nm.startswith("fp8pt:"):
            new, k = fp8_gemm_twin(src, nm[6:])
        elif nm.startswith("g_gemm_q4_0_swiglu"):
            new, k = swiglu_twin(src, nm)
        elif nm.startswith("g_gemm_"):
            new, k = gemm_twin(src, nm)
        elif "_q8" in nm:
            new, k = icodes_twin(src, nm)
        else:
            new, k = values_twin(src, nm)
        ks.append(k); print("ok", new)
    # the card's own generic helpers the kernels call (g_store_row etc.) come along as text
    helpers = "".join(re.findall(r"(?ms)^func\.def inline @g_store_row\(.*?^\}\n", src))
    body = "\n".join(ks)
    if os.environ.get("NVF_GLOBAL", "mul") == "inv":
        # compressed-tensors NVFP4 (QUASAR): value = fp4 x scale / weight_global_scale -> every NVFP4 global load becomes
        # its reciprocal (the FP8 per-tensor scale %f8_gs is a multiply and is not touched)
        cnt = [0]
        def inv(mm):
            cnt[0] += 1; i, v, src = mm["i"], mm["v"], mm["src"]
            return (f"{i}%{v}_raw = view.load {src}[0] : view<1xf32> -> f32\n{i}%{v}_one{cnt[0]} = scalar.constant 1.0 : f32\n"
                    f"{i}%{v} = scalar.divf %{v}_one{cnt[0]}, %{v}_raw : f32\n")
        body, k_inv = re.subn(r"(?m)^(?P<i> +)%(?P<v>nvf_gs|hg) = view\.load (?P<src>%(?:nvf_gv|hg_v))\[0\] : view<1xf32> -> f32\n", inv, body)
        assert k_inv >= 1 and "view<2xf32>" not in body, ("NVF_GLOBAL=inv", k_inv)
        print("ok reciprocal globals", k_inv)
    open(out, "w").write("target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n" + HELPER + ICODES + FP8PT_HELPER + helpers + body)
