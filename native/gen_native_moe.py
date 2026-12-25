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
"""cl-nvfp4 native-format program, M3: MoE decode kernels for NVFP4 / MXFP8 / FP8 AS PUBLISHED, generated from the M1/M2
GEMVs (gen_nvpub_gemv.py, gen_mx_gemv.py) by a text transform, so every format gets the same MoE shape:
  down:  y[a, n] = global[e] * sum_k W[e, n, k] x[a, k],   e = ids[a]   (one row of x per ASSIGNMENT a = token x top-k slot)
  gu:    y[a, i] = act(global[e] * W[e, gate(i)] . x[t], global[e] * W[e, up(i)] . x[t]),  t = a / topk,  i < I
         rows: inter (Inkling: gate 2i, up 2i+1) or concat (gate i, up I+i); act: silu (SwiGLU: g*sigmoid(g)*u) or
         situ (Inkling: 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25), with tanh(z) = 2 sigmoid(2z) - 1 as the card computes it)
weights are the published per-expert tensors stacked [E, N, ...] (codes [E, N, K/2] / fp8 [E, N, K], scales likewise);
global is [E] f32 (Inkling: amax[e]/denominator; modelopt: weight_scale_2 per expert; MXFP8: ones).
usage: gen_native_moe.py <out.loom> <nvpub|mxe4m3|mxe5m2> dn|gu:<silu|situ>:<inter|concat> <K>[r<R>]..."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_nvpub_gemv as nv, gen_mx_gemv as mx  # noqa: E402


def moe_dn(k, fmt):
    name = re.search(r'export\("(g_mv_\w+)"\)', k).group(1)
    new = name.replace("g_mv_", "g_moe_dn_", 1)
    k = k.replace(name, new)
    k, a = re.subn(r"\} launch\(%n_arg: index, %tokens_arg: index, %x: buffer,", "} launch(%n_arg: index, %tokens_arg: index, %ids: buffer, %x: buffer,", k)
    # expert of this assignment, then per-expert code / scale bases
    k, b = re.subn(r"(  %tok = index\.assume %tok_id \[lt\(%tok_id, %tokens\)\] : index\n)",
                   r"\1  %ids_z = index.constant 0 : offset\n  %ids_view = buffer.view %ids[%ids_z] : buffer -> view<[%tokens]xi32>\n"
                   r"  %eid32 = view.load %ids_view[%tok] : view<[%tokens]xi32> -> i32\n"
                   r"  %eid64 = scalar.extui %eid32 : i32 to i64\n  %eidx = index.cast %eid64 : i64 to index\n"
                   r"  %eid = index.assume %eidx [range(%eidx, 0, 4095)] : index\n", k)
    k, c = re.subn(r"(  %code_row = index\.constant \d+ : offset\n  %scale_row = index\.constant \d+ : offset\n)",
                   r"\1  %e_code_bytes = index.scale %n, %code_row : index, offset -> offset\n  %e_code = index.scale %eid, %e_code_bytes : index, offset -> offset\n"
                   r"  %e_scale_bytes = index.scale %n, %scale_row : index, offset -> offset\n  %e_scale = index.scale %eid, %e_scale_bytes : index, offset -> offset\n", k)
    k, d = re.subn(r"    %cr = index\.scale %row, %code_row : index, offset -> offset\n",
                   "    %cr0 = index.scale %row, %code_row : index, offset -> offset\n    %cr = index.add %cr0, %e_code : offset\n", k)
    k, e = re.subn(r"    %sr = index\.scale %row, %scale_row : index, offset -> offset\n",
                   "    %sr0 = index.scale %row, %scale_row : index, offset -> offset\n    %sr = index.add %sr0, %e_scale : offset\n", k)
    k, f = re.subn(r"    %g_view = buffer\.view %glob\[%zero\] : buffer -> view<1xf32>\n    %gs = view\.load %g_view\[0\] : view<1xf32> -> f32\n",
                   "    %g_view = buffer.view %glob[%zero] : buffer -> view<4096xf32>\n    %gs = view.load %g_view[%eid] : view<4096xf32> -> f32\n", k)
    assert (a, b, c, d, e, f) == (1, 1, 1, 1, 1, 1), (new, a, b, c, d, e, f)
    return k

ACTS = {
    "silu": """    %gsg = scalar.logisticf<afn> %gg : f32
    %gsl = scalar.mulf %gg, %gsg : f32
    %value = scalar.mulf %gsl, %uu : f32
""",
    "situ": """    %oa_beta = scalar.constant 4.0 : f32
    %oa_invb2 = scalar.constant 0.5 : f32
    %oa_lb = scalar.constant 25.0 : f32
    %oa_invlb2 = scalar.constant 0.08 : f32
    %oa_two = scalar.constant 2.0 : f32
    %oa_one = scalar.constant 1.0 : f32
    %oa_g2 = scalar.mulf %gg, %oa_invb2 : f32
    %oa_gs2 = scalar.logisticf<afn> %oa_g2 : f32
    %oa_gt = scalar.fmaf %oa_gs2, %oa_two, %zero_f : f32
    %oa_gtanh = scalar.subf %oa_gt, %oa_one : f32
    %oa_gb = scalar.mulf %oa_beta, %oa_gtanh : f32
    %oa_gsig = scalar.logisticf<afn> %gg : f32
    %oa_gact = scalar.mulf %oa_gb, %oa_gsig : f32
    %oa_u2 = scalar.mulf %uu, %oa_invlb2 : f32
    %oa_us2 = scalar.logisticf<afn> %oa_u2 : f32
    %oa_ut = scalar.fmaf %oa_us2, %oa_two, %zero_f : f32
    %oa_utanh = scalar.subf %oa_ut, %oa_one : f32
    %oa_uact = scalar.mulf %oa_lb, %oa_utanh : f32
    %value = scalar.mulf %oa_gact, %oa_uact : f32
""",
}


def moe_gu(k, fmt, act, lay):
    k = moe_dn(k, fmt)
    name = re.search(r'export\("(g_moe_dn_\w+)"\)', k).group(1)
    new = name.replace("g_moe_dn_", f"g_moe_gu{act}{lay}_", 1)
    k = k.replace(name, new)
    rep = [
        ("} launch(%n_arg: index, %tokens_arg: index, %ids: buffer,", "} launch(%n_arg: index, %tokens_arg: index, %topk_arg: index, %ids: buffer,"),
        # x is per TOKEN: row a / topk
        ("  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x",
         "  %topk = index.assume %topk_arg [range(%topk_arg, 1, 64)] : index\n  %xrows = index.div %tokens, %topk : index\n"
         "  %xt_v = index.div %tok, %topk : index\n  %xt = index.assume %xt_v [lt(%xt_v, %xrows)] : index\n"
         "  %x_view = buffer.view %x[%zero] : buffer -> view<[%xrows]x"),
        # an expert holds 2I rows
        ("  %e_code_bytes = index.scale %n, %code_row : index, offset -> offset\n",
         "  %n2 = index.add %n, %n : index\n  %e_code_bytes = index.scale %n2, %code_row : index, offset -> offset\n"),
        ("  %e_scale_bytes = index.scale %n, %scale_row : index, offset -> offset\n",
         "  %e_scale_bytes = index.scale %n2, %scale_row : index, offset -> offset\n"),
    ]
    for a, b in rep:
        assert k.count(a) == 1, a; k = k.replace(a, b)
    k, nx = re.subn(r"vector\.load %x_view\[%tok, %g, %c0\] : view<\[%tokens\]x(\d+)x32xf32>", r"vector.load %x_view[%xt, %g, %c0] : view<[%xrows]x\1x32xf32>", k)
    assert nx == 1, nx
    # loop body: two rows (gate, up) per output row
    a = k.index("    %cr0 = index.scale %row, %code_row"); b = k.index("  }\n  kernel.barrier<workgroup>", a)
    body = k[a:b]                                  # up to (not including) the scf.for's closing brace
    gate_row = "%row2" if lay == "inter" else "%row"
    up_row = "%row2p" if lay == "inter" else "%rown"
    rows = ("    %row2 = index.add %row, %row : index\n    %row2p = index.add %row2, %c1 : index\n" if lay == "inter"
            else "    %rown = index.add %row, %n : index\n")
    def half(tag, rv, slot):
        t = body.replace("%row, %code_row", f"{rv}, %code_row").replace("%row, %scale_row", f"{rv}, %scale_row")
        for v in ("cr0", "cr", "co", "sr0", "sr", "so", "part", "wv", "d", "s"):
            t = re.sub(rf"%{v}\b", f"%{v}_{tag}", t)
        t = t.replace(f"view.store %s_{tag}, %pv[%rb, %wave]", f"view.store %s_{tag}, %pv[{slot}, %rb, %wave]")
        return t
    newbody = rows + half("g", gate_row, 0) + half("u", up_row, 1)
    k = k[:a] + newbody + k[b:]
    k, nv_ = re.subn(r"view<(\d+)x(\d+)xf32>", r"view<2x\1x\2xf32>", k)
    k = k.replace("index.constant %d : offset" % 0, "index.constant 0 : offset")
    # part buffer x2
    m = re.search(r"%part_bytes = index\.constant (\d+) : offset", k); k = k.replace(m.group(0), f"%part_bytes = index.constant {2 * int(m.group(1))} : offset")
    # epilogue: reduce both, global, activation
    a = k.index("    %t = scf.for %ww"); b = k.index("    %orow_v = index.add %row0, %rr")
    reduce = k[a:k.index("    %g_view", a)]
    tg = reduce.replace("%t = ", "%tg = ").replace("%pv[%rr, %bw]", "%pv[0, %rr, %bw]")
    tu = reduce.replace("%t = ", "%tu = ").replace("%pv[%rr, %bw]", "%pv[1, %rr, %bw]")
    for v in ("ww", "acc", "bw", "p", "nx"):
        tg = re.sub(rf"%{v}\b", f"%{v}_g", tg); tu = re.sub(rf"%{v}\b", f"%{v}_u", tu)
    glob = ("    %g_view = buffer.view %glob[%zero] : buffer -> view<4096xf32>\n    %gs = view.load %g_view[%eid] : view<4096xf32> -> f32\n"
            "    %gg = scalar.mulf %tg, %gs : f32\n    %uu = scalar.mulf %tu, %gs : f32\n")
    k = k[:a] + tg + tu + glob + ACTS[act] + k[b:]
    assert "%t," not in k and "%t :" not in k
    return k


def base(fmt, K, R):
    if fmt == "nvpub":
        return nv.kernel(K, R), nv.HELPERS
    f = fmt[2:]
    return mx.kernel(f, K, R), mx.HELPER.format(FMT=f, T=mx.TYPES[f])


if __name__ == "__main__":
    out, fmt, op = sys.argv[1], sys.argv[2], sys.argv[3]
    assert op == "dn" or op.startswith("gu:"), op
    specs = [tuple(int(v) for v in a.split("r")) if "r" in a else (int(a), 1) for a in sys.argv[4:]]
    ks, helper = [], None
    for K, R in specs:
        k, helper = base(fmt, K, R)
        ks.append(moe_dn(k, fmt) if op == "dn" else moe_gu(k, fmt, *op.split(":")[1:]))
    body = "target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n"
    body += "\n// cl-nvfp4 native/gen_native_moe.py (private loom-kernels)\n" + helper + "".join(ks)
    open(out, "w").write(body); print("ok", out, [re.search(r'export\("(\w+)"\)', k).group(1) for k in ks])
