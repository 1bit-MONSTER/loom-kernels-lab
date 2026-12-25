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
"""cl-nvfp4 native-format program, M3: MoE PREFILL GEMMs (sorted / indirect tiles) for NVFP4 / MXFP8 AS PUBLISHED, from any
loom-fun card's g_moe_ggu_q8_0_fused_f16o_k{K}* (gate/up + its activation) and g_moe_gdn_q8_0_f16o_k{K}* (down) kernels
(loom-fun programs, Apache-2.0). Tiles, rowmap, MMA, epilogue + activation stay the card's; the weight loads become
the native ones (gen_nvpub_gemm / gen_mx_gemm load_sub), expert and up offsets are re-derived from the kernel's own
constants, and the per-expert global (NVFP4: [E] f32) or 2^(SREF-127) (MXFP8) folds into the per-row inverse.
Gate/up row layout: concat (the GGUF's: up rows at +I) or inter (published Inkling w13: gate 2i, up 2i+1).
Launch: the card's, with %wsc (scales) and, for NVFP4 only, %wg (global [E] f32) after the last weight buffer.
usage: gen_native_moe_gemm.py <card llm.loom> <out.loom> <nvpub|mxe4m3|mxe5m2> <inter|concat> <SREF or 0> <kernel>..."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_nvpub_gemm as nvg, gen_mx_gemm as mxg  # noqa: E402

PER32 = {"nvpub": (16, 2), "mxe4m3": (32, 1), "mxe5m2": (32, 1)}   # (code bytes, scale bytes) per 32 values
Q8 = 34


def must(k, old, new, n=1):
    assert k.count(old) == n, (old[:90], k.count(old))
    return k.replace(old, new)


def convert(text, name, fmt, lay, sref):
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.def )', text)
    assert m, name
    k = m.group(0); gu = "_ggu_" in name
    K = int(re.search(r"_k(\d+)", name).group(1))
    cb, sbb = PER32[fmt]
    new = name.replace("_q8_0_", f"_{fmt}_" + ("" if lay == "concat" or not gu else "inter_"), 1)
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    # NVFP4 carries a per-expert global [E] (%wg); MXFP8 has none (its 2^(SREF-127) is a constant), so MX adds only %wsc
    gl = "%wsc: buffer, %wg: buffer" if fmt == "nvpub" else "%wsc: buffer"
    k = must(k, "%w2: buffer, %y: buffer" if gu else "%w: buffer, %y: buffer",
             (f"%w2: buffer, {gl}, %y: buffer" if gu else f"%w: buffer, {gl}, %y: buffer"))
    eb = int(re.search(r"%expert_bytes = index\.constant (\d+) : offset", k).group(1))
    rows = eb // (K // 32 * Q8); assert rows * (K // 32 * Q8) == eb, (eb, K)
    k = must(k, f"  %expert_bytes = index.constant {eb} : offset\n  %expert_off = index.scale %expert, %expert_bytes : index, offset -> offset\n",
             f"  %expert_bytes = index.constant {rows * K // 32 * cb} : offset\n  %expert_off = index.scale %expert, %expert_bytes : index, offset -> offset\n"
             f"  %sexpert_bytes = index.constant {rows * K // 32 * sbb} : offset\n  %sexpert_off = index.scale %expert, %sexpert_bytes : index, offset -> offset\n"
             + ("  %ng_z = index.constant 0 : offset\n  %ng_view = buffer.view %wg[%ng_z] : buffer -> view<4096xf32>\n"
                "  %ng_gs = view.load %ng_view[%expert] : view<4096xf32> -> f32\n" if fmt == "nvpub" else ""))
    k = must(k, "  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset\n",
             f"  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset\n  %s_b = index.constant {sbb} : offset\n"
             "  %s_row_bytes = index.scale %blocks, %s_b : index, offset -> offset\n")
    k, nbb = re.subn(r"(%block_bytes2?) = index\.constant 34 : offset", rf"\1 = index.constant {cb} : offset", k)
    if gu:
        ub = int(re.search(r"%up_bytes = index\.constant (\d+) : offset", k).group(1)); I = ub // (K // 32 * Q8)
        if lay == "inter":
            k = must(k, "  %w_row_origin0 = index.scale %w_out_row, %row_bytes : index, offset -> offset\n",
                     "  %w_pub_row = index.add %w_out_row, %w_out_row : index\n  %w_row_origin0 = index.scale %w_pub_row, %row_bytes : index, offset -> offset\n")
            k = must(k, f"  %up_bytes = index.constant {ub} : offset\n  %w2_row_origin = index.add %w_row_origin, %up_bytes : offset\n",
                     "  %w2_row_origin = index.add %w_row_origin, %row_bytes : offset\n"
                     "  %s_row_origin0 = index.scale %w_pub_row, %s_row_bytes : index, offset -> offset\n"
                     "  %w_row_origin_s = index.add %s_row_origin0, %sexpert_off : offset\n"
                     "  %w2_row_origin_s = index.add %w_row_origin_s, %s_row_bytes : offset\n")
        else:
            k = must(k, f"  %up_bytes = index.constant {ub} : offset\n  %w2_row_origin = index.add %w_row_origin, %up_bytes : offset\n",
                     f"  %up_bytes = index.constant {I * K // 32 * cb} : offset\n  %w2_row_origin = index.add %w_row_origin, %up_bytes : offset\n"
                     "  %s_row_origin0 = index.scale %w_out_row, %s_row_bytes : index, offset -> offset\n"
                     "  %w_row_origin_s = index.add %s_row_origin0, %sexpert_off : offset\n"
                     f"  %s_up_bytes = index.constant {I * K // 32 * sbb} : offset\n  %w2_row_origin_s = index.add %w_row_origin_s, %s_up_bytes : offset\n")
    else:
        k = must(k, "  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n",
                 "  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n"
                 "  %s_row_origin0 = index.scale %w_out_row, %s_row_bytes : index, offset -> offset\n"
                 "  %w_row_origin_s = index.add %s_row_origin0, %sexpert_off : offset\n")
    # loads (the shared native load bodies read %wsc at <base>_s)
    sub = (lambda mm: nvg.load_sub(mm)) if fmt == "nvpub" else (lambda mm: mxg.load_sub(mm, fmt[2:], sref))
    k, nl = nvg.LOAD.subn(sub, k)
    if fmt == "nvpub":
        k = re.sub(r"(\} launch\([^\n]*\{\n)", lambda mm: mm.group(1) + nvg.CONSTS.replace(
            "  %nv_gsv = buffer.view %wg[%nv_zero] : buffer -> view<1xf32>\n  %nv_gs = view.load %nv_gsv[0] : view<1xf32> -> f32\n", ""), k, count=1)
        post = "%ng_gs"
    else:
        T = mxg.T[fmt[2:]]
        k, ns = re.subn(r"(?m)^(?P<i> +)%(?P<v>\w+) = vector\.sitofp %(?P<c>\w+_codes) : vector<16xi8> to vector<16xf16>$",
                        lambda mm: (f"{mm['i']}%{mm['v']}_f8 = vector.bitcast %{mm['c']} : vector<16xi8> to vector<16x{T}>\n"
                                    f"{mm['i']}%{mm['v']} = vector.extf %{mm['v']}_f8 : vector<16x{T}> to vector<16xf16>"), k)
        assert ns >= 1
        k = re.sub(r"(\} launch\([^\n]*\{\n)", lambda mm: mm.group(1) + f"  %nv_sref_bits = scalar.constant {sref << 23} : i32\n  %nv_sref = scalar.bitcast %nv_sref_bits : i32 to f32\n", k, count=1)
        post = "%nv_sref"
    k, ni = re.subn(r"(?P<i> +)%inverse16 = vector\.splat %inverse : vector<16xf32>\n",
                    lambda mm: f"{mm['i']}%inverse_g = scalar.mulf %inverse, {post} : f32\n{mm['i']}%inverse16 = vector.splat %inverse_g : vector<16xf32>\n", k)
    assert nl >= 1 and ni == 1 and nbb >= 1, (new, nl, ni, nbb)
    assert not re.search(r"view\.load %\w+_scale_view\[0\] : view<1xf16>", k), new
    return new, k


def main():
    src, out, fmt, lay, sref = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    res = []
    for name in sys.argv[6:]:
        new, k = convert(src, name, fmt, lay, sref); res.append(k.rstrip() + "\n"); print("ok", new)
    hdr = "target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n\n"
    open(out, "w").write(hdr + "\n".join(res))


if __name__ == "__main__":
    main()
