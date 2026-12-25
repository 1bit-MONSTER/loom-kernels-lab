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
"""cl-nvfp4 M4(a): arm A ("as published") on the MAINLINE layout = the r8 re-card (recard_mainline.py output) with layers
20-23's routed experts read as the PUBLISHED MXFP8 (1bit-MONSTER/Inkling-2-Mini-MXFP8-experts, byte-identical tensors):
  params: blk.L.ffn_{gate_up,down}_exps (unsloth's Q8_0 re-quant) -> model.llm.layers.L.mlp.experts.{w13,w2}_weight(+_scale)
  decode: g_moe_{gu,dn}_q8_0_*_r2 -> mxfp8_moe_v2.loom's g_moe_{gu,dn}_mxfp8_*_r4 (same launch ABI, + the scale view)
  prefill: g_moe_{ggu,gdn}_q8_0_*_{m128i,s64i} -> native/gen_native_moe_gemm.py MXFP8 kernels (published INTERLEAVED w13)
L0-19 (NVFP4 in the GGUF, byte-identical to the published codes) are untouched; they already run the card's NVFP4 kernels.
usage: splice_armA_r8.py <recarded r8 card dir> <out dir> [SREF]"""
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SRC, OUT = sys.argv[1], sys.argv[2]; SREF = int(sys.argv[3]) if len(sys.argv) > 3 else 111   # L20-23 E8M0 bytes are 113..118
E, K, I = 128, 2304, 1152
GU, GUS, DN, DNS = E * 2 * I * K, E * 2 * I * K // 32, E * K * I, E * K * I // 32
OLD_GU, OLD_DN = 721944576, 360972288
STEP = {44: 20, 45: 21, 46: 22, 47: 23}
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns(".git", "parameter"))
p = os.path.join(OUT, "program", "llm.loom"); llm = open(p).read()
n = {}
for st, L in STEP.items():
    P = f"model.llm.layers.{L}.mlp.experts"
    for kind, old_name, old_sz, new in (
            ("gu", "ffn_gate_up_exps", OLD_GU, [("gu", "w13_weight", GU), ("gus", "w13_weight_scale", GUS)]),
            ("dn", "ffn_down_exps", OLD_DN, [("dn", "w2_weight", DN), ("dns", "w2_weight_scale", DNS)])):
        old = f'  %m_{kind}_{st} = command.parameter %weights, "blk.{L}.{old_name}.weight" : view<{old_sz}xi8>\n'
        rep = "".join(f'  %m_{v}_{st} = command.parameter %weights, "{P}.{t}" : view<{sz}xi8>\n' for v, t, sz in new)
        c = llm.count(old); assert c == 2, (st, kind, c); llm = llm.replace(old, rep); n["params"] = n.get("params", 0) + c
    S = str(st)
    vg, vgs, vd, vds = f"view<{GU}xi8>", f"view<{GUS}xi8>", f"view<{DN}xi8>", f"view<{DNS}xi8>"
    reps = [
        (rf"kernel\.launch @g_moe_gu_q8_0_fused_q8_k2304_r2(\[[^\]]*\])\(([^)]*), %m_gu_{S}, %m_gu_{S}, ([^)]*)\) : (\[[^\]]*\])\(([^)]*), view<{OLD_GU}xi8>, view<{OLD_GU}xi8>, ([^)]*)\)",
         rf"kernel.launch @g_moe_gu_mxfp8_fused_q8_k2304_r4\1(\2, %m_gu_{S}, %m_gus_{S}, \3) : \4(\5, {vg}, {vgs}, \6)"),
        (rf"kernel\.launch @g_moe_dn_q8_0_q8_k1152_r2(\[[^\]]*\])\(([^)]*), %m_dn_{S}, ([^)]*)\) : (\[[^\]]*\])\(([^)]*), view<{OLD_DN}xi8>, ([^)]*)\)",
         rf"kernel.launch @g_moe_dn_mxfp8_q8_k1152_r4\1(\2, %m_dn_{S}, %m_dns_{S}, \3) : \4(\5, {vd}, {vds}, \6)"),
    ]
    for v in ("m128i", "s64i"):
        reps += [
            (rf"kernel\.launch @g_moe_ggu_q8_0_fused_f16o_k2304_{v}(\[[^\]]*\])\(([^)]*), %m_gu_{S}, %m_gu_{S}, ([^)]*)\) : (\[[^\]]*\])\(([^)]*), view<{OLD_GU}xi8>, view<{OLD_GU}xi8>, ([^)]*)\)",
             rf"kernel.launch @g_moe_ggu_mxe4m3_inter_fused_f16o_k2304_{v}\1(\2, %m_gu_{S}, %m_gu_{S}, %m_gus_{S}, \3) : \4(\5, {vg}, {vg}, {vgs}, \6)"),
            (rf"kernel\.launch @g_moe_gdn_q8_0_f16o_k1152_{v}(\[[^\]]*\])\(([^)]*), %m_dn_{S}, ([^)]*)\) : (\[[^\]]*\])\(([^)]*), view<{OLD_DN}xi8>, ([^)]*)\)",
             rf"kernel.launch @g_moe_gdn_mxe4m3_f16o_k1152_{v}\1(\2, %m_dn_{S}, %m_dns_{S}, \3) : \4(\5, {vd}, {vds}, \6)"),
        ]
    for pat, rep in reps:
        llm, c = re.subn(pat, rep, llm); key = pat.split("@")[1].split("(")[0][:40]; n[key] = n.get(key, 0) + c
        assert c >= 1, (st, key, c)
assert not re.search(r"%m_(gu|dn)_4[4-7]\b[^\n]*view<(721944576|360972288)xi8>", llm), "a Q8_0 use of L20-23 experts is left"
# kernels: v2 decode (as published, from inkling2) + generated MXFP8 prefill GEMMs, each placed before its source kernel
def kernels_of(text):
    return {m.group(1): m.group(0) for m in re.finditer(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\).*?(?=^(?:kernel|func|command|template|check)\.def |\Z)', text)}
v2 = open(os.path.join(HERE, "mxfp8_moe_v2.loom")).read()
v2_helpers = "".join(re.findall(r"(?ms)^func\.def inline @\w+\(.*?^\}\n", v2))
v2k = kernels_of(v2)
tmp = os.path.join(OUT, ".gen.loom")
subprocess.run([sys.executable, os.path.join(ROOT, "native", "gen_native_moe_gemm.py"), p if False else os.path.join(SRC, "program", "llm.loom"), tmp, "mxe4m3", "inter", str(SREF),
                "g_moe_ggu_q8_0_fused_f16o_k2304_m128i", "g_moe_ggu_q8_0_fused_f16o_k2304_s64i", "g_moe_gdn_q8_0_f16o_k1152_m128i", "g_moe_gdn_q8_0_f16o_k1152_s64i"], check=True, capture_output=True)
gk = kernels_of(open(tmp).read()); os.remove(tmp)
ins = {"g_moe_gu_q8_0_fused_q8_k2304_r2": v2k["g_moe_gu_mxfp8_fused_q8_k2304_r4"], "g_moe_dn_q8_0_q8_k1152_r2": v2k["g_moe_dn_mxfp8_q8_k1152_r4"]}
for v in ("m128i", "s64i"):
    ins[f"g_moe_ggu_q8_0_fused_f16o_k2304_{v}"] = gk[f"g_moe_ggu_mxe4m3_inter_fused_f16o_k2304_{v}"]
    ins[f"g_moe_gdn_q8_0_f16o_k1152_{v}"] = gk[f"g_moe_gdn_mxe4m3_f16o_k1152_{v}"]
for src_name, ktext in ins.items():
    j = llm.index(f'export("{src_name}")'); j = llm.rindex("\nkernel.def", 0, j) + 1
    llm = llm[:j] + f"// ---- cl-nvfp4 M4(a): MXFP8 as published (engine#3333) ----\n" + ktext.rstrip() + "\n\n" + llm[j:]
first_kernel = llm.index("\nkernel.def") + 1
llm = llm[:first_kernel] + "// ---- cl-nvfp4: MXFP8 decode helpers (mxfp8_moe_v2.loom) ----\n" + v2_helpers + "\n" + llm[first_kernel:]
open(p, "w").write(llm)
# model.json + lock: + the published MXFP8 subset file
mp = os.path.join(OUT, "model.json"); m = json.load(open(mp))
m["model"]["id"] = "Inkling-2-Mini-native"
m["model"]["name"] = "Inkling-2-Mini (Loom; routed experts as published: NVFP4 L0-19, MXFP8 L20-23; mainline GGUF layout)"
files = m["variants"]["gguf"]["services"]["chat"]["parameters"]["model"]["files"]
files.append({"path": "parameter/Inkling-2-Mini-MXFP8-experts.safetensors", "format": "safetensors", "origin": "@mxfp8/Inkling-2-Mini-MXFP8-experts.safetensors"})
m["origins"]["mxfp8"] = {"kind": "hf", "repository": "1bit-MONSTER/Inkling-2-Mini-MXFP8-experts", "revision": "a9955dddd10125865cbd76a720d9530c6be89ab4"}
json.dump(m, open(mp, "w"), indent=1)
lp = os.path.join(OUT, "model.json.lock"); lk = json.load(open(lp))
lk["origins"]["mxfp8"] = {"requested": m["origins"]["mxfp8"], "resolved": {"revision": m["origins"]["mxfp8"]["revision"]}}
lk["files"].append({"origin": "@mxfp8/Inkling-2-Mini-MXFP8-experts.safetensors", "size": 4204267656, "sha256": "3ef844b57270b474d15377aff110778f89a69db452bf7644198250adc8688367"})
json.dump(lk, open(lp, "w"), indent=2)
print("ok", n)
