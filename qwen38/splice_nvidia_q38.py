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
"""cl-nvfp4 M4(b) step S1: rebind the loom-fun Quark-MXFP4 Qwen3.8-27B card (MIT) to nvidia/Qwen3.8-27B-NVFP4 AS PUBLISHED.
Tensor names are the same in both checkpoints; dtypes differ per tensor kind and every kind has a UNIQUE MXFP4 view size,
so each (args)/(types) list - command.parameter, kernel.launch, template.apply, template.decl/def - is rewritten by type:
  NVFP4 (mlp gate/up/down)   codes same bytes; scale K/32 -> K/16 bytes; + global '<scale>_g' view<4xi8> (= weight_scale_2)
  FP8 per-tensor (attention q/k/v/o, GDN in_proj_qkv/z, out_proj)  codes x2 bytes; scale -> view<4xi8> (= weight_scale)
  BF16 (GDN in_proj_a/b)     codes x4 bytes; the scale slot is bound to the weight itself (kernel ignores it)
then every MXFP4 kernel launch is renamed by its weight's dtype (MAP below). Launches with no mapping are LISTED (= the
kernel work left) and the run fails unless --report-only.
usage: splice_nvidia_q38.py <card llm.loom> <out llm.loom> [--report-only]"""
import re, sys, collections

SRC, OUT = sys.argv[1], sys.argv[2]; REPORT = "--report-only" in sys.argv
# --profile quasar (owner 27 Nov): QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 (compressed-tensors nvfp4-pack-quantized): EVERY linear
# NVFP4 as X.weight_packed / X.weight_scale (E4M3 per 16) / X.weight_global_scale, value = fp4 x scale / global (measured:
# low nibble = even element, rel 0.086 vs BF16 on L0 gate_proj); lm_head BF16 as in the base card -> no head step.
PROFILE = sys.argv[sys.argv.index("--profile") + 1] if "--profile" in sys.argv else "nvidia"
assert PROFILE in ("nvidia", "quasar"), PROFILE
NV, FP8, BF = "NVFP4", "FP8", "BF16"
# MXFP4 view size -> (dtype, role, new size)
# MXFP4 view size -> (dtype, role, new size), DERIVED from the card's own parameter declarations (any qwen35 size; the 27B
# table below is kept as a check). Each tensor kind has a unique MXFP4 view size in a card; a size shared by two kinds of
# different dtype is refused.
KIND_DT = {"nvidia": [("mlp.", NV), ("self_attn.", FP8), ("in_proj_qkv", FP8), ("in_proj_z", FP8), ("out_proj", FP8),
                      ("in_proj_a", BF), ("in_proj_b", BF)],
           "quasar": [("mlp.", NV), ("self_attn.", NV), ("linear_attn.", NV)]}
def kind_dt(name):
    for k, dt in KIND_DT[PROFILE]:
        if k in name: return dt
    return None
def derive_sizes(text):
    # only QUANTIZED linears count: a .weight with a .weight_scale partner (the base card's MXFP4 planes). A tensor without
    # one is kept as the card has it (QUASAR 4B: GDN in_proj_a/b are BF16) and must not share a quantized view size.
    P = re.findall(r'command\.parameter %weights, "(model\.language_model\.layers\.\d+\.[^"]+?)" : view<(\d+)xi8>', text)
    names = {n for n, _ in P}
    quant = {n[: -len(".weight")] for n in names if n.endswith(".weight") and n + "_scale" in names}
    seen, other = {}, {}
    for full, z in P:
        z = int(z)
        stem = full[: -len(".weight_scale")] if full.endswith(".weight_scale") else full[: -len(".weight")] if full.endswith(".weight") else None
        if stem in quant and kind_dt(stem) is not None:
            key = (kind_dt(stem), "w" if full.endswith(".weight") else "s")
            assert seen.get(z, key) == key, f"view size {z} is shared by {seen[z]} and {key}: not size-keyable"
            seen[z] = key
        else:
            other.setdefault(z, full)
    clash = {z: other[z] for z in other if z in seen}
    assert not clash, f"an unquantized tensor shares a quantized view size (the rewrite is size-keyed): {clash}"
    out = {}
    w_new = {}
    for z, (dt, role) in seen.items():
        if role == "w": new = {NV: z, FP8: 2 * z, BF: 4 * z}[dt]; out[z] = (dt, "w", new)
    # a scale's new size: NV = 2x (E4M3 per 16), FP8 = the 4-byte scalar, BF = its weight's new size (scale slot rebinds)
    for m in re.finditer(r'command\.parameter %weights, "(model\.language_model\.layers\.\d+\.[^"]+?)\.weight" : view<(\d+)xi8>\n\s*%\w+ = command\.parameter %weights, "\1\.weight_scale" : view<(\d+)xi8>', text):
        dt = kind_dt(m.group(1))
        if dt is None or m.group(1) not in quant: continue
        zw, zs = int(m.group(2)), int(m.group(3))
        out[zs] = (dt, "s", {NV: 2 * zs, FP8: 4, BF: out[zw][2]}[dt])
    assert all(r in {"w", "s"} for _, r, _ in out.values()) and len(out) == len(seen), ("derive", len(out), len(seen))
    return out
SIZES_27B = {44564480: (NV, "w", 44564480), 2785280: (NV, "s", 5570560),
         26214400: (FP8, "w", 52428800), 1638400: (FP8, "s", 4),
         31457280: (FP8, "w", 62914560), 1966080: (FP8, "s", 4),
         15728640: (FP8, "w", 31457280), 983040: (FP8, "s", 4),
         2621440: (FP8, "w", 5242880), 163840: (FP8, "s", 4),
         122880: (BF, "w", 491520), 7680: (BF, "s", 491520)}
if PROFILE == "quasar":   # all NVFP4: codes keep their bytes, scales K/32 -> K/16, + the global
    SIZES_27B = {z: (NV, r, z if r == "w" else 2 * z) for z, (_, r, _) in SIZES_27B.items()}
s = open(SRC).read()
n = collections.Counter()
SIZES = derive_sizes(s)
# a size whose BYTES change (NVFP4 scales, FP8, BF16) must belong to quantized tensors only, anywhere in the program (MTP,
# vision, head): the rewrite is size-keyed, so a same-size unquantized view would be corrupted silently
_qn = {m.group(1) for m in re.finditer(r'command\.parameter %weights, "(model\.language_model\.layers\.\d+\.[^"]+?)\.weight_scale"', s)}
for _m in re.finditer(r'command\.parameter %\w+, "([^"]+)" : view<(\d+)xi8>', s):
    _nm, _z = _m.group(1), int(_m.group(2))
    if _z in SIZES and SIZES[_z][2] != _z:
        _stem = _nm[: -len(".weight_scale")] if _nm.endswith(".weight_scale") else _nm[: -len(".weight")] if _nm.endswith(".weight") else None
        assert _stem in _qn, f"{_nm} (view {_z}) shares a size the rewrite CHANGES with a quantized tensor: not size-keyable"
if set(SIZES) == set(SIZES_27B): assert SIZES == SIZES_27B, "derived table disagrees with the 27B table"
print("size table:", len(SIZES), "entries", "(= the 27B table)" if SIZES == SIZES_27B else "(derived)")

def split_top(t):
    out, d, cur = [], 0, ""
    for ch in t:
        if ch in "<([": d += 1
        if ch in ">)]": d -= 1
        if ch == "," and d == 0: out.append(cur.strip()); cur = ""
        else: cur += ch
    if cur.strip(): out.append(cur.strip())
    return out

def vsz(t):
    m = re.fullmatch(r"view<(\d+)xi8>", t.strip()); return int(m.group(1)) if m else None

# 0. the card's rdna4 '*_f8*' template defs feed fp8 ACTIVATIONS to GEMMs whose tables map E2M1 x 2^E8M0 to fp8 bytes -
#    exact for MXFP4 only (NVFP4's E4M3 scale and BF16 do not fit). Every such def takes its rdna3 sibling's body (f16 path),
#    with each kernel's _rdna4 twin where the card exports one.
exports = set(re.findall(r'export\("(\w+)"\)', s))
targets = {k: t for t, k in re.findall(r'kernel\.def target\(@(\w+)\) export\("(\w+)"\)', s)}
DEF = r"(?ms)^template\.def<@(\w+)> target\(@(rdna3|rdna4)\) (@\w+)\(([^)]*)\) \{\n(.*?)^\}\n"
bodies = {(m.group(1), m.group(2)): m.group(5) for m in re.finditer(DEF, s)}
def r4(body):
    def k(m):
        name = m.group(1)
        if name + "_rdna4" in exports: return f"kernel.launch @{name}_rdna4"
        assert targets.get(name) != "rdna3", f"{name} is rdna3-only and has no _rdna4 twin"
        return m.group(0)
    return re.sub(r"kernel\.launch @(\w+)", k, body)
def redef(m):
    tp, tgt = m.group(1), m.group(2)
    if tgt != "rdna4" or "_f8" not in m.group(5) or (tp, "rdna3") not in bodies: return m.group(0)
    n["rdna4 f8 def -> rdna3 body"] += 1
    return m.group(0).replace(m.group(5), r4(bodies[(tp, "rdna3")]))
s = re.sub(DEF, redef, s)
left_f8 = re.findall(r"kernel\.launch @(g_\w*mxfp4s\w*_f8\w*)", s)

# 1. parameters: scales of NVFP4 gain a _g twin bound to weight_scale_2; FP8 scale -> 4 bytes; BF16 scale -> the weight
def par(m):
    ind, var, name, sz = m.group(1), m.group(2), m.group(3), int(m.group(4))
    if sz not in SIZES or "language_model.layers" not in name: return m.group(0)
    dt, role, new = SIZES[sz]; n[f"param {dt} {role}"] += 1
    if role == "w":
        if PROFILE == "quasar": name = name + "_packed"
        return f'{ind}{var} = command.parameter %weights, "{name}" : view<{new}xi8>'
    base = name[: -len("_scale")]
    if dt == NV:
        gname = base + "_global_scale" if PROFILE == "quasar" else name + "_2"
        return (f'{ind}{var} = command.parameter %weights, "{name}" : view<{new}xi8>\n'
                f'{ind}{var}_g = command.parameter %weights, "{gname}" : view<4xi8>')
    if dt == FP8: return f'{ind}{var} = command.parameter %weights, "{name}" : view<4xi8>'
    return f'{ind}{var} = command.parameter %weights, "{base}" : view<{new}xi8>'
s = re.sub(r'(?m)^(\s*)(%\w+) = command.parameter %weights, "([^"]+)" : view<(\d+)xi8>', par, s)

# 2. typed lists: launches + template.apply  (args) : [..](types)   and signatures  (%a: T, ...)
def fix_pair(args, types):
    A, T = split_top(args), split_top(types); assert len(A) == len(T), (args, types)
    oa, ot, dts = [], [], []
    for a, t in zip(A, T):
        z = vsz(t)
        if z in SIZES:
            dt, role, new = SIZES[z]; dts.append(dt)
            oa.append(a); ot.append(f"view<{new}xi8>")
            if dt == NV and role == "s": oa.append(a + "_g"); ot.append("view<4xi8>")
        else: oa.append(a); ot.append(t)
    return ", ".join(oa), ", ".join(ot), dts

launch_dt = collections.Counter(); unmapped = collections.Counter()
def L(m):
    k, grid, args, gt, types = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    a, t, dts = fix_pair(args, types)
    if dts: n["launch rebound"] += 1
    # only the card's own MXFP4 kernels are renamed: another kernel can carry a view of the same size (QUASAR 4B: the MTP
    # block's BF16 k/v_proj = 5,242,880 B = the MXFP4 o_proj codes); NVFP4 codes keep their bytes, so its types stay valid
    k2 = rename(k, set(dts)) if dts and "mxfp4s" in k else k
    return f"kernel.launch @{k2}{grid}({a}) : {gt}({t})"
def A(m):
    tp, args, types = m.group(1), m.group(2), m.group(3)
    a, t, dts = fix_pair(args, types)
    if dts: n["apply rebound"] += 1
    return f"template.apply<@{tp}>({a}) : ({t})"
def SIG(m):
    head, body = m.group(1), m.group(2)
    P = split_top(body); out = []
    for p in P:
        v, t = p.split(":", 1); z = vsz(t)
        if z in SIZES:
            dt, role, new = SIZES[z]; out.append(f"{v.strip()}: view<{new}xi8>")
            if dt == NV and role == "s": out.append(f"{v.strip()}_g: view<4xi8>")
            n["sig param"] += 1
        else: out.append(p)
    return f"{head}({', '.join(out)})"

MAP = {}  # (old kernel, dtype) -> new kernel; filled by the rules below
def rename(k, dts):
    assert len(dts) == 1, (k, dts); dt = dts.pop()
    m = re.fullmatch(r"g_mv_mxfp4s_k(\d+)(_t\d+)?(_q8)?(_r\d+)?", k)
    if m:
        K, tN, q8, R = m.group(1), m.group(2) or "", m.group(3) or "", m.group(4) or ""
        if dt == NV:  new = k.replace("mxfp4s", "nvfp4p")                      # gen_nvfp4_from_mxfp4s twins (same names)
        elif dt == FP8: new = f"g_mv_fp8pt_k{K}_{'q8' if q8 else 'f32'}_r{(R or '_r1')[2:]}"   # gen_card_fp8 (tokens generic)
        else: new = f"g_mv_bf16_k{K}_{'q8' if q8 else 'f32'}_r{(R or '_r1')[2:]}"
    else:
        m = re.fullmatch(r"g_gemm_mxfp4s_(store|swiglu)(_f8)?(_m\d+)?(_rdna4)?", k)
        if m and dt == NV: new = k.replace("mxfp4s", "nvfp4p").replace("_f8_m256", "_m128")   # f8 tables can't carry NVFP4
        elif m and dt == FP8: new = k.replace("mxfp4s", "fp8pt").replace("_f8_m256", "_m128")
        elif m: new = None
        else: new = None
    if new is None: unmapped[(k, dt)] += 1; return k
    launch_dt[(k, dt, new)] += 1; return new

s = re.sub(r"kernel\.launch @(\w+)(\[[^\]]*\])\(([^)]*)\) : (\[[^\]]*\])\(([^)]*)\)", L, s)
s = re.sub(r"template\.apply<@(\w+)>\(([^)]*)\) : \(([^)]*)\)", A, s)
s = re.sub(r"(?m)^(template\.(?:decl|def<@\w+>(?: target\(@\w+\))?) @\w+)\(([^)]*)\)", SIG, s)

print(dict(n))
for (k, dt, new), c in sorted(launch_dt.items()): print(f"  {c:4d} {dt:5s} {k} -> {new}")
if unmapped:
    print("UNMAPPED (kernel work left):")
    for (k, dt), c in sorted(unmapped.items()): print(f"  {c:4d} {dt:5s} {k}")
NEWS = {v[2] for v in SIZES.values()}   # 15728640 -> 31457280 = the old q_proj size: only check sizes never produced
left = re.findall(r"view<(?:" + "|".join(str(z) for z, v in SIZES.items() if z not in NEWS) + r")xi8>", s)
print("old-size views left:", len(left), "| mxfp4s f8 launches left:", len(left_f8), sorted(set(left_f8))[:6])
# 2b. lm_head is NVFP4 in nvidia's checkpoint: the card's prepared Q8_0 '#vN' (verify) and Q4_0 '#pN' (proposal, vocab
#     prefix 0..65811) splits are dropped; every head launch binds the FULL published tensors (read at the global row)
#     and runs g_head_nv_* (head_twin). weights.loom is unchanged: its prep runs only for requested names, and all 368
#     other prep keys are BF16 in nvidia's checkpoint too (checked on the real headers, 27 Nov).
V, KH = 248320, 5120
HW, HS = V * KH // 2, V * KH // 16
def head_params(text):
    out, done = [], set()
    cmd = None
    for line in text.split("\n"):
        if line.startswith("command.def"): cmd = line
        m = re.match(r'(\s*)%head_p\d+ = command\.parameter %(weights|w_phead), "lm_head\.weight#[vp]\d+" : view<\d+xi8>$', line)
        if m:
            n["head split param dropped"] += 1
            if cmd not in done:
                # bind through the SAME buffer the splits used: llm_mtp_propose's %w_phead is a stage binding of its own
                # (prepare.loom binds b0 and b1); leaving it without a parameter fails registration with
                # "stage does not match the token runner bindings" (measured 27 Nov, q38nv_b)
                done.add(cmd); i, buf = m.group(1), m.group(2)
                out += [f'{i}%lmh_w = command.parameter %{buf}, "lm_head.weight" : view<{HW}xi8>',
                        f'{i}%lmh_s = command.parameter %{buf}, "lm_head.weight_scale" : view<{HS}xi8>',
                        f'{i}%lmh_g = command.parameter %{buf}, "lm_head.weight_scale_2" : view<4xi8>']
            continue
        out.append(line)
    return "\n".join(out)
if PROFILE == "nvidia": s = head_params(s)
heads = set()
def HL(m):
    k, grid, args, gt, types = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    A, T = split_top(args), split_top(types); oa, ot, hit = [], [], 0
    for a, t in zip(A, T):
        if re.fullmatch(r"%head_p\d+", a): oa += ["%lmh_w", "%lmh_s", "%lmh_g"]; ot += [f"view<{HW}xi8>", f"view<{HS}xi8>", "view<4xi8>"]; hit += 1
        else: oa.append(a); ot.append(t)
    assert hit == 1, (k, args)
    heads.add(k); n["head launch"] += 1
    return f"kernel.launch @{k.replace('g_head_mv_', 'g_head_nv_', 1)}{grid}({', '.join(oa)}) : {gt}({', '.join(ot)})"
if PROFILE == "nvidia": s = re.sub(r"kernel\.launch @(g_head_mv_\w+)(\[[^\]]*\])\(([^)]*)\) : (\[[^\]]*\])\(([^)]*)\)", HL, s)
_left = [l.strip()[:160] for l in s.split("\n") if ("%head_p" in l or "lm_head.weight#" in l) and not l.lstrip().startswith("//")]
assert PROFILE != "nvidia" or not _left, ("a head split use is left", len(_left), _left[:4])

# 3. kernels: generate exactly the renamed set from the card's own (MIT) kernels with our generators, add them once
import os, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
want = sorted({new for (k, dt, new) in launch_dt})
src_of = {new: k for (k, dt, new) in launch_dt}
nv_args, f8_specs = sorted(heads), []
for w in want:
    k = src_of[w]
    if w.startswith(("g_mv_nvfp4p_", "g_gemm_nvfp4p_")): nv_args.append(k)
    elif w.startswith("g_gemm_fp8pt_"): nv_args.append("fp8pt:" + k)
    else:
        m = re.fullmatch(r"g_mv_(fp8pt|bf16)_k(\d+)_(q8|f32)_r(\d+)", w); assert m, w
        f8_specs.append(f"{m.group(3)}:{m.group(2)}:{m.group(4)}" + (":bf16" if m.group(1) == "bf16" else ""))
gen = ""
with tempfile.TemporaryDirectory() as td:
    for script, args in (("gen_nvfp4_from_mxfp4s.py", nv_args), ("gen_card_fp8.py", f8_specs)):
        if not args: continue
        env = dict(os.environ, NVF_GLOBAL="inv" if PROFILE == "quasar" else "mul")
        subprocess.run([sys.executable, os.path.join(HERE, script), SRC, f"{td}/k.loom"] + args, check=True, capture_output=True, env=env)
        t = open(f"{td}/k.loom").read()
        t = re.sub(r"(?m)^(target\.decl @device|amdgpu\.target<[^>]*> @rdna[34])\n", "", t)
        t = re.sub(r"(?ms)^func\.def inline @g_store_row\(.*?^\}\n", "", t)   # the card's own copy stays
        gen += t
defs = re.findall(r"(?m)^func\.def inline (@\w+)\(", gen)
dup = [d for d in set(defs) if defs.count(d) > 1]
for d in dup:   # helpers both generator files carry: keep the first copy
    blocks = list(re.finditer(r"(?ms)^func\.def inline " + re.escape(d) + r"\(.*?^\}\n", gen))
    for b in reversed(blocks[1:]): gen = gen[:b.start()] + gen[b.end():]
got = set(re.findall(r'export\("(\w+)"\)', gen)); assert got >= set(want), sorted(set(want) - got)
first = s.index("\nkernel.def") + 1
s = s[:first] + "// ---- cl-nvfp4 M4(b): nvidia/Qwen3.8-27B-NVFP4 as published (loom-kernels qwen38/) ----\n" + gen + "\n" + s[first:]
print("kernels added:", len(got), "| helpers:", sorted(set(defs)))
open(OUT, "w").write(s)
if (unmapped or left or left_f8) and not REPORT: sys.exit(1)
