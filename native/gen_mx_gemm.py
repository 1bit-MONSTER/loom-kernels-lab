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
"""cl-nvfp4 native-format program, M2: WMMA prefill GEMM for MXFP8 AS PUBLISHED (E4M3/E5M2 [N, K] + E8M0 [N, K/32]), from a
loom-fun card's g_gemm_q8_0_store* (Apache-2.0) like gen_nvpub_gemm.py; same launch (%w codes, %wsc scales, %wg global).
Staging is f16 (the WMMA input): piece = extf(fp8) * 2^(e - SREF), both exact in f16 when every scale byte e of the
tensor satisfies the generator's range check; 2^(SREF - 127) and the global fold into the per-row inverse.
SREF is per tensor: choose_sref(scales, fmt) picks the largest that keeps max |fp8| * 2^(e - SREF) in f16 and refuses
(raises) if the smallest e would push fp8's lowest bit below f16's 2^-24 (then the tensor needs an f32-staged path).
usage: gen_mx_gemm.py <llm.loom> <out.loom> <e4m3|e5m2> <SREF> <g_gemm_q8_0_store kernel>..."""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_nvpub_gemm as nv  # noqa: E402

T = {"e4m3": "f8E4M3", "e5m2": "f8E5M2"}
# fp8 max exponent (largest |value| < 2^(MAXE+1)) and lowest bit (subnormal LSB) as powers of two
LIM = {"e4m3": (8, -9), "e5m2": (15, -16)}


def choose_sref(scale_bytes, fmt):
    import numpy as np
    e = np.asarray(scale_bytes).astype(int).ravel(); e = e[e != 255]
    hi, lo = int(e.max()), int(e.min())
    maxe, lsb = LIM[fmt]
    sref = hi - (15 - maxe)                       # top: maxe + (hi - sref) <= 15 (f16's largest exponent)
    if lsb + (lo - sref) < -24:
        raise ValueError(f"MXFP8 {fmt} scale bytes span {lo}..{hi}: no f16-exact SREF (needs f32 staging)")
    return sref


def load_sub(m, fmt, sref):
    i, p, buf, base = m["i"], m["p"], m["buf"], m["base"]
    L = lambda s: f"{i}{s}\n"
    return "".join([
        L(f"%{p}_nb32 = index.mul %{p}_block, %c32 : index"),
        L(f"%{p}_ncol = index.add %{p}_nb32, %{p}_half : index"),
        L(f"%{p}_ncolo = index.cast %{p}_ncol : index to offset"),
        L(f"%{p}_nqa = index.add %{base}, %{p}_ncolo : offset"),
        L(f"%{p}_nblko = index.cast %{p}_block : index to offset"),
        L(f"%{p}_nsa = index.add %{base}_s, %{p}_nblko : offset"),
        L(f"%{p}_nsv = buffer.view %wsc[%{p}_nsa] : buffer -> view<1xi8>"),
        L(f"%{p}_nsb = view.load %{p}_nsv[0] : view<1xi8> -> i8"),
        L(f"%{p}_ne = scalar.extui %{p}_nsb : i8 to i32"),
        L(f"%{p}_nref = scalar.constant {sref - 127} : i32"),
        L(f"%{p}_nd = scalar.subi %{p}_ne, %{p}_nref : i32"),     # e - sref + 127 = f32 biased exponent of 2^(e - sref)
        L(f"%{p}_nc23 = scalar.constant 23 : i32"),
        L(f"%{p}_nbits = scalar.shli %{p}_nd, %{p}_nc23 : i32"),
        L(f"%{p}_npow = scalar.bitcast %{p}_nbits : i32 to f32"),
        L(f"%{p}_scale_half = scalar.fptrunc %{p}_npow : f32 to f16"),
        L(f"%{p}_nqv = buffer.view %{buf}[%{p}_nqa] : buffer -> view<16xi8>"),
        L(f"%{p}_codes = vector.load %{p}_nqv[0] : view<16xi8> -> vector<16xi8>"),
    ])


def convert(text, name, fmt, sref):
    m = re.search(r'(?ms)^kernel\.def target\(@\w+\) export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.def )', text)
    assert m, name
    k = m.group(0)
    new = name.replace("_q8_0_", f"_mx{fmt}_")
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    k, nsig = re.subn(r"(\} launch\([^\n]*%w: buffer), ", r"\1, %wsc: buffer, %wg: buffer, ", k, count=1)
    k, nl = nv.LOAD.subn(lambda mm: load_sub(mm, fmt, sref), k)
    k, nb = re.subn(r"(%block_bytes2?) = index\.constant 34 : offset", r"\1 = index.constant 32 : offset", k)
    k, nbb = re.subn(r"(%\w*row_origin_bb) = index\.constant 34 : index", r"\1 = index.constant 32 : index", k)
    k, nrs = re.subn(r"(?m)^(?P<i> +)%(?P<v>\w*w2?_row_origin) = index\.scale %(?P<r>\w+), %row_bytes2? : index, offset -> offset$",
                     lambda mm: (f"{mm['i']}%{mm['v']} = index.scale %{mm['r']}, %row_bytes : index, offset -> offset\n"
                                 f"{mm['i']}%{mm['v']}_srb = index.scale %blocks, %nv_b1 : index, offset -> offset\n"
                                 f"{mm['i']}%{mm['v']}_s = index.scale %{mm['r']}, %{mm['v']}_srb : index, offset -> offset"), k)
    k, ns = re.subn(r"(?m)^(?P<i> +)%(?P<v>\w+) = vector\.sitofp %(?P<c>\w+_codes) : vector<16xi8> to vector<16xf16>$",
                    lambda mm: (f"{mm['i']}%{mm['v']}_f8 = vector.bitcast %{mm['c']} : vector<16xi8> to vector<16x{T[fmt]}>\n"
                                f"{mm['i']}%{mm['v']} = vector.extf %{mm['v']}_f8 : vector<16x{T[fmt]}> to vector<16xf16>"), k)
    k, ni = re.subn(r"(?P<i> +)%inverse16 = vector\.splat %inverse : vector<16xf32>\n",
                    lambda mm: (f"{mm['i']}%inverse_g = scalar.mulf %inverse, %nv_gs : f32\n"
                                f"{mm['i']}%inverse_r = scalar.mulf %inverse_g, %nv_sref : f32\n"
                                f"{mm['i']}%inverse16 = vector.splat %inverse_r : vector<16xf32>\n"), k)
    consts = ("  %nv_zero = index.constant 0 : offset\n  %nv_b1 = index.constant 1 : offset\n"
              "  %nv_gsv = buffer.view %wg[%nv_zero] : buffer -> view<1xf32>\n  %nv_gs = view.load %nv_gsv[0] : view<1xf32> -> f32\n"
              f"  %nv_sref_bits = scalar.constant {sref << 23} : i32\n  %nv_sref = scalar.bitcast %nv_sref_bits : i32 to f32\n")
    k = re.sub(r"(\} launch\([^\n]*\{\n)", lambda mm: mm.group(1) + consts, k, count=1)
    assert nsig == 1 and nl >= 1 and ni == 1 and nrs >= 1 and ns >= 1 and (nb + nbb) >= 1, (name, nsig, nl, nb, nbb, nrs, ns, ni)
    assert not re.search(r"view\.load %\w+_scale_view\[0\] : view<1xf16>", k), name
    assert not re.search(r"vector\.sitofp %\w+_codes : vector<16xi8> to vector<16xf16>", k), name
    return new, k, (nl, nb + nbb, nrs, ns)


def main():
    src, out, fmt, sref = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3], int(sys.argv[4])
    res = []
    for name in sys.argv[5:]:
        new, k, st = convert(src, name, fmt, sref)
        res.append(k.rstrip() + "\n"); print("ok", new, "loads/bytes/origins/stagings", st)
    open(out, "w").write("target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n\n" + "\n".join(res))


if __name__ == "__main__":
    main()
