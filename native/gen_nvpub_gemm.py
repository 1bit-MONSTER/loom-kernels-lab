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
"""cl-nvfp4 native-format program, M1: prefill GEMM (WMMA) for NVFP4 AS PUBLISHED, from a loom-fun card's
g_gemm_q8_0_store{,_m128,_m256} (+ _rdna4 twins; loom-fun programs, Apache-2.0): tiles, staging, MMA schedule and
epilogue stay the card's; only the weight loads change. Launch gains two buffers after %w:
  %w   codes  u8 [N, K/2]  (published pair order: low nibble = even k)
  %wsc scales u8 [N, K/16] (E4M3 bytes, one per 16 k)
  %wg  global f32 [1]      (folded into the per-row inverse the card applies before the store)
Each staged 16-value piece at column col: 8 code bytes at row*K/2 + col/2 -> doubled E2M1 (-12..12, int8) for low and
high nibbles -> vector.interleave (published order); its scale byte at row*K/16 + col/16 -> UE4M3 (= E4M3 x 0.5) as
f16. Products are exact in f16, as in gen_nvfp4_gemm.py (the ggml-layout twin).
usage: gen_nvpub_gemm.py <llm.loom of a loom-fun card> <out.loom> <g_gemm_q8_0_store kernel>..."""
import re, sys

LOAD = re.compile(
    r"(?P<i> +)%(?P<p>\w+)_block_add = index\.scale %(?P=p)_block, %block_bytes2? : index, offset -> offset\n"
    r" +%(?P=p)_block_origin = index\.add %(?P<base>\w+), %(?P=p)_block_add : offset\n"
    r" +%(?P=p)_half_bytes = .*\n"
    r" +%(?P=p)_code_origin0 = .*\n"
    r" +%(?P=p)_code_origin = .*\n"
    r" +%(?P=p)_scale_view = buffer\.view %(?P<buf>\w+)\[%(?P=p)_block_origin\] : buffer -> view<1xf16>\n"
    r" +%(?P=p)_code_view = buffer\.view %(?P=buf)\[%(?P=p)_code_origin\] : buffer -> view<16xi8>\n"
    r" +%(?P=p)_scale_half = view\.load %(?P=p)_scale_view\[0\] : view<1xf16> -> f16\n"
    r" +%(?P=p)_codes = vector\.load %(?P=p)_code_view\[0\] : view<16xi8> -> vector<16xi8>\n")
CONSTS = """  %nv_zero = index.constant 0 : offset
  %nv_c2 = index.constant 2 : index
  %nv_c16 = index.constant 16 : index
  %nv_b2 = index.constant 2 : offset
  %nv_m15 = vector.splati 15 : vector<8xi8>
  %nv_s4 = vector.splati 4 : vector<8xi8>
  %nv_k0 = scalar.constant 0 : i8
  %nv_k1 = scalar.constant 1 : i8
  %nv_k2 = scalar.constant 2 : i8
  %nv_k3 = scalar.constant 3 : i8
  %nv_k4 = scalar.constant 4 : i8
  %nv_k6 = scalar.constant 6 : i8
  %nv_k8 = scalar.constant 8 : i8
  %nv_k12 = scalar.constant 12 : i8
  %nv_n1 = scalar.constant -1 : i8
  %nv_n2 = scalar.constant -2 : i8
  %nv_n3 = scalar.constant -3 : i8
  %nv_n4 = scalar.constant -4 : i8
  %nv_n6 = scalar.constant -6 : i8
  %nv_n8 = scalar.constant -8 : i8
  %nv_n12 = scalar.constant -12 : i8
  %nv_cb = vector.from_elements %nv_k0, %nv_k1, %nv_k2, %nv_k3, %nv_k4, %nv_k6, %nv_k8, %nv_k12, %nv_k0, %nv_n1, %nv_n2, %nv_n3, %nv_n4, %nv_n6, %nv_n8, %nv_n12 : vector<16xi8>
  %nv_gsv = buffer.view %wg[%nv_zero] : buffer -> view<1xf32>
  %nv_gs = view.load %nv_gsv[0] : view<1xf32> -> f32
"""


def load_sub(m):
    i, p, buf, base = m["i"], m["p"], m["buf"], m["base"]
    L = lambda s: f"{i}{s}\n"
    return "".join([
        L(f"%{p}_nb32 = index.mul %{p}_block, %c32 : index"),
        L(f"%{p}_ncol = index.add %{p}_nb32, %{p}_half : index"),
        L(f"%{p}_nc2 = index.div %{p}_ncol, %nv_c2 : index"),
        L(f"%{p}_nc2o = index.cast %{p}_nc2 : index to offset"),
        L(f"%{p}_nqa = index.add %{base}, %{p}_nc2o : offset"),
        L(f"%{p}_nc16 = index.div %{p}_ncol, %nv_c16 : index"),
        L(f"%{p}_nc16o = index.cast %{p}_nc16 : index to offset"),
        L(f"%{p}_nsa = index.add %{base}_s, %{p}_nc16o : offset"),
        L(f"%{p}_nsv = buffer.view %wsc[%{p}_nsa] : buffer -> view<1xi8>"),
        L(f"%{p}_nsb = view.load %{p}_nsv[0] : view<1xi8> -> i8"),
        L(f"%{p}_ux0 = scalar.extui %{p}_nsb : i8 to i32"),
        L(f"%{p}_uc127 = scalar.constant 127 : i32"),
        L(f"%{p}_uc8 = scalar.constant 8 : i32"),
        L(f"%{p}_uc952 = scalar.constant 952 : i32"),
        L(f"%{p}_uc20 = scalar.constant 20 : i32"),
        L(f"%{p}_uz = scalar.constant 0.0 : f32"),
        L(f"%{p}_usub = scalar.constant 0.0009765625 : f32"),
        L(f"%{p}_ux = scalar.andi %{p}_ux0, %{p}_uc127 : i32"),
        L(f"%{p}_uis_sub = scalar.cmpi ult, %{p}_ux, %{p}_uc8 : i32"),
        L(f"%{p}_uis_nan = scalar.cmpi eq, %{p}_ux0, %{p}_uc127 : i32"),
        L(f"%{p}_uman = scalar.uitofp %{p}_ux : i32 to f32"),
        L(f"%{p}_usv = scalar.mulf %{p}_uman, %{p}_usub : f32"),
        L(f"%{p}_uxb = scalar.addi %{p}_ux, %{p}_uc952 : i32"),
        L(f"%{p}_ubits = scalar.shli %{p}_uxb, %{p}_uc20 : i32"),
        L(f"%{p}_unv = scalar.bitcast %{p}_ubits : i32 to f32"),
        L(f"%{p}_unz = scf.select %{p}_uis_sub, %{p}_usv, %{p}_unv : f32"),
        L(f"%{p}_nsf = scf.select %{p}_uis_nan, %{p}_uz, %{p}_unz : f32"),
        L(f"%{p}_scale_half = scalar.fptrunc %{p}_nsf : f32 to f16"),
        L(f"%{p}_nqv = buffer.view %{buf}[%{p}_nqa] : buffer -> view<8xi8>"),
        L(f"%{p}_npay = vector.load %{p}_nqv[0] : view<8xi8> -> vector<8xi8>"),
        L(f"%{p}_nlo = vector.andi %{p}_npay, %nv_m15 : vector<8xi8>"),
        L(f"%{p}_nsh = vector.shrui %{p}_npay, %nv_s4 : vector<8xi8>"),
        L(f"%{p}_nhi = vector.andi %{p}_nsh, %nv_m15 : vector<8xi8>"),
        L(f"%{p}_nlc = vector.table.lookup %nv_cb[%{p}_nlo] : vector<16xi8>, vector<8xi8> -> vector<8xi8>"),
        L(f"%{p}_nhc = vector.table.lookup %nv_cb[%{p}_nhi] : vector<16xi8>, vector<8xi8> -> vector<8xi8>"),
        L(f"%{p}_codes = vector.interleave<0> %{p}_nlc, %{p}_nhc : vector<8xi8>, vector<8xi8> -> vector<16xi8>"),
    ])


def convert(text, name):
    m = re.search(r'(?ms)^kernel\.def target\(@\w+\) export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.def )', text)
    assert m, name
    k = m.group(0)
    new = name.replace("_q8_0_", "_nvpub_")
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    k, nsig = re.subn(r"(\} launch\([^\n]*%w: buffer), ", r"\1, %wsc: buffer, %wg: buffer, ", k, count=1)
    k, nl = LOAD.subn(load_sub, k)
    # published codes: 16 bytes per 32-value block (row bytes = k/32 * 16)
    k, nb = re.subn(r"(%block_bytes2?) = index\.constant 34 : offset", r"\1 = index.constant 16 : offset", k)
    k, nbb = re.subn(r"(%\w*row_origin_bb) = index\.constant 34 : index", r"\1 = index.constant 16 : index", k)
    # a scale-row origin next to every weight-row origin: row * (blocks * 2)
    k, nrs = re.subn(r"(?m)^(?P<i> +)%(?P<v>\w*w2?_row_origin) = index\.scale %(?P<r>\w+), %row_bytes2? : index, offset -> offset$",
                     lambda mm: (f"{mm['i']}%{mm['v']} = index.scale %{mm['r']}, %row_bytes : index, offset -> offset\n"
                                 f"{mm['i']}%{mm['v']}_srb = index.scale %blocks, %nv_b2 : index, offset -> offset\n"
                                 f"{mm['i']}%{mm['v']}_s = index.scale %{mm['r']}, %{mm['v']}_srb : index, offset -> offset"), k)
    k, ni = re.subn(r"(?P<i> +)%inverse16 = vector\.splat %inverse : vector<16xf32>\n",
                    lambda mm: f"{mm['i']}%inverse_g = scalar.mulf %inverse, %nv_gs : f32\n{mm['i']}%inverse16 = vector.splat %inverse_g : vector<16xf32>\n", k)
    k = re.sub(r"(\} launch\([^\n]*\{\n)", lambda mm: mm.group(1) + CONSTS, k, count=1)
    assert nsig == 1 and nl >= 1 and ni == 1 and nrs >= 1 and (nb + nbb) >= 1, (name, nsig, nl, nb, nbb, nrs, ni)
    # no Q8_0 f16 scale or 16-byte code LOAD may remain (a few dead view declarations whose values arrive as loop
    # carries from the converted prefetch loads may stay; nothing reads them)
    assert not re.search(r"view\.load %\w+_scale_view\[0\] : view<1xf16>", k), name
    assert not re.search(r"vector\.load %\w+_code_view\[0\] : view<16xi8>", k), name
    return new, k, (nl, nb + nbb, nrs)


def main():
    src = open(sys.argv[1]).read()
    out = []
    for name in sys.argv[3:]:
        new, k, st = convert(src, name)
        out.append(k.rstrip() + "\n"); print("ok", new, "loads", st[0], "byte consts", st[1], "row origins", st[2])
    open(sys.argv[2], "w").write("target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n\n" + "\n".join(out))


if __name__ == "__main__":
    main()
