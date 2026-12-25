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
"""cl-nvfp4 M5 for Qwen3.8-27B-NVFP4-native: replacement tensors for the CPU ARBITER's weight-equivalent GGUF = the
BF16 GGUF of Qwen3.8-27B (box work/cl-i679/models/q38-27b-kld, arch qwen35) with every tensor nvidia QUANTIZED
replaced by nvidia's published values as F16 (decode exact in f64, then F16 rounding 2^-11 relative; same precedent as
the Inkling eqv arms): ffn_gate/up/down (NVFP4), attn_q/k/v/output (FP8), GDN attn_qkv / attn_gate / ssm_out (FP8),
output.weight (NVFP4). BF16 tensors in nvidia's checkpoint are left as the GGUF has them (checked: --check-bf16).
Mapping check (every tensor): 64 sampled rows vs the BF16 GGUF's own rows, relative L2 must be in the quantization range
(NVFP4 < 0.2, FP8 < 0.08) - a row permutation or wrong name shows up as ~1.4.
Box CPU only (numpy, stdlib; one tensor at a time, < 8 GB RSS). Writes <OUT>/<gguf name>.bin + a manifest on stdout.
--exact (27 Nov): EXACT values and ~half the size, for the box RAM budget: NVFP4 tensors as ggml NVFP4 blocks (the published
E4M3 scale bytes as is, nibbles reordered to ggml's j/j+8 order) + '<base>.scale' F32 [1] = weight_scale_2; FP8 tensors as
their E4M3 values in F16 (exact) + '<base>.scale' = weight_scale. The pinned llama.cpp loads every '.scale' in its generic
pass and multiplies it after the matmul (qwen35: wq/wk/wv/wo/wqkv/wqkv_gate/ssm_out/ffn_*/output). Each written tensor is
decoded back (ref.nvfp4_ggml_blocks x scale) and compared with the published decode: must be exact.
usage: eqv_q38.py <nvidia dir> <bf16 gguf> <out dir> [--only NAME] [--exact]"""
import json, os, re, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "native"))
import ref  # noqa: E402

NV, GG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
EXACT = "--exact" in sys.argv
# --profile quasar: QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 (compressed-tensors): every linear NVFP4 as X.weight_packed /
# X.weight_scale / X.weight_global_scale with value = fp4 x scale / global -> '.scale' = float32(1 / global), the same
# reciprocal the Loom twins use (NVF_GLOBAL=inv). Needs --exact. ALPHA_PERM=1 also tiles ssm_alpha/beta rows (decided by
# the mapping check, not assumed).
PROFILE = sys.argv[sys.argv.index("--profile") + 1] if "--profile" in sys.argv else "nvidia"
assert PROFILE in ("nvidia", "quasar") and (PROFILE == "nvidia" or EXACT), PROFILE
WKEY, GKEY = (".weight_packed", ".weight_global_scale") if PROFILE == "quasar" else (".weight", ".weight_scale_2")
ALPHA_PERM = PROFILE == "quasar" or os.environ.get("ALPHA_PERM") == "1"   # quasar: ssm_alpha/beta ARE tiled (measured: 1.297 untiled, 0.086 tiled, L0)
os.makedirs(OUT, exist_ok=True)
# --- nvidia safetensors (mmap) ---
st = {}
for f in sorted(os.listdir(NV)):
    if not f.endswith(".safetensors"): continue
    p = os.path.join(NV, f); fh = open(p, "rb"); n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n)); h.pop("__metadata__", None)
    mm = np.memmap(p, np.uint8, "r")
    for k, v in h.items(): st[k] = (mm, 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1], v["dtype"], v["shape"])
def raw(k):
    mm, a, b, _, _ = st[k]; return mm[a:b]
# --- GGUF tensor table ---
gf = open(GG, "rb"); hdr = gf.read(64 << 20); o = 4
def r(fmt):
    global o; v = struct.unpack_from(fmt, hdr, o); o += struct.calcsize(fmt); return v[0]
def s_():
    global o; n = r("<Q"); v = hdr[o:o + n]; o += n; return v
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def val(t):
    global o
    if t == 8: return s_()
    if t == 9:
        at = r("<I"); n = r("<Q")
        if at == 8:
            for _ in range(n): s_()
        else: o += SZ[at] * n
        return None
    return r({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t])
ver = r("<I"); nt = r("<Q"); nkv = r("<Q"); align = 32
for _ in range(nkv):
    k = s_().decode(); t = r("<I"); v = val(t)
    if k == "general.alignment": align = v
tinfo = {}
for _ in range(nt):
    nm = s_().decode(); nd = r("<I"); dims = [r("<Q") for _ in range(nd)]; t = r("<I"); off = r("<Q"); tinfo[nm] = (dims, t, off)
data0 = (o + align - 1) // align * align
gmm = np.memmap(GG, np.uint8, "r")
def gguf_rows(nm, rows):
    dims, t, off = tinfo[nm]; assert t == 30, (nm, t)   # BF16
    K = dims[0]; a = data0 + off
    out = np.empty((len(rows), K), np.float64)
    for i, rr in enumerate(rows):
        b = np.frombuffer(gmm[a + rr * K * 2: a + (rr + 1) * K * 2].tobytes(), np.uint16)
        out[i] = (b.astype(np.uint32) << 16).view(np.float32)
    return out
# --- mapping HF -> GGUF ---
MAP = [(r"model\.language_model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj", lambda m: f"blk.{m[1]}.ffn_{m[2]}.weight", "nvfp4"),
       (r"model\.language_model\.layers\.(\d+)\.self_attn\.(q|k|v)_proj", lambda m: f"blk.{m[1]}.attn_{m[2]}.weight", "fp8"),
       (r"model\.language_model\.layers\.(\d+)\.self_attn\.o_proj", lambda m: f"blk.{m[1]}.attn_output.weight", "fp8"),
       (r"model\.language_model\.layers\.(\d+)\.linear_attn\.in_proj_qkv", lambda m: f"blk.{m[1]}.attn_qkv.weight", "fp8"),
       (r"model\.language_model\.layers\.(\d+)\.linear_attn\.in_proj_z", lambda m: f"blk.{m[1]}.attn_gate.weight", "fp8"),
       (r"model\.language_model\.layers\.(\d+)\.linear_attn\.out_proj", lambda m: f"blk.{m[1]}.ssm_out.weight", "fp8"),
       (r"lm_head", lambda m: "output.weight", "nvfp4")]
if PROFILE == "quasar":
    MAP = [(p, f, "nvfp4") for p, f, _ in MAP] + [
        (r"model\.language_model\.layers\.(\d+)\.linear_attn\.in_proj_a", lambda m: f"blk.{m[1]}.ssm_alpha.weight", "nvfp4"),
        (r"model\.language_model\.layers\.(\d+)\.linear_attn\.in_proj_b", lambda m: f"blk.{m[1]}.ssm_beta.weight", "nvfp4")]
BAR = {"nvfp4": 0.2, "fp8": 0.08}
jobs = []
for k in sorted(st):
    if not k.endswith(WKEY) or st[k][3] not in ("U8", "F8_E4M3"): continue
    base = k[: -len(WKEY)]
    for pat, fn, kind in MAP:
        m = re.fullmatch(pat, base)
        if m: jobs.append((base, fn(m), kind)); break
    else:
        if not base.startswith(("model.visual", "mtp.")): sys.exit(f"unmapped quantized tensor {k}")
print(f"# {len(jobs)} tensors to replace", file=sys.stderr)
# GDN geometry from the checkpoint's config (27B: 16 K heads x 3 = 48 V heads; Qwen3.5-4B: 16 x 2 = 32), head dim 128.
# The qwen35 GGUF converter tiles the V heads: GGUF head i = HF head (i % nK) * r + i // nK, r = nV / nK (found on 27B L0 at
# cosine 1.0; the mapping check re-proves it per tensor on every checkpoint).
_tc = json.load(open(os.path.join(NV, "config.json"))); _tc = _tc.get("text_config", _tc)
NK, NVH = _tc["linear_num_key_heads"], _tc["linear_num_value_heads"]; DK, DV = _tc["linear_key_head_dim"], _tc["linear_value_head_dim"]
assert NVH % NK == 0, (NK, NVH)
VP = np.array([(i % NK) * (NVH // NK) + i // NK for i in range(NVH)]); QK = 2 * NK * DK
GDN_V = (".attn_gate.weight", ".attn_qkv.weight", ".ssm_out.weight") + ((".ssm_alpha.weight", ".ssm_beta.weight") if ALPHA_PERM else ())
rng = np.random.default_rng(7); worst = {}
for base, gname, kind in jobs:
    if ONLY and gname != ONLY: continue
    _, _, _, _, shape = st[base + WKEY]; N = shape[0]
    dims, t, _ = tinfo[gname]; K = dims[0]; assert dims[1] == N, (gname, dims, shape)
    fn = os.path.join(OUT, gname + ".bin"); fo = open(fn, "wb"); chunks = []
    CH = max(1, (1 << 27) // (K * 8))   # rows per chunk (~128 MB f64)
    for r0 in range(0, N, CH):
        r1 = min(N, r0 + CH)
        if kind == "nvfp4":
            codes = np.asarray(raw(base + WKEY)).reshape(N, K // 2)[r0:r1]
            sc = np.asarray(raw(base + ".weight_scale")).reshape(N, K // 16)[r0:r1]
            g = np.frombuffer(raw(base + GKEY).tobytes(), np.float32)[0]
            if PROFILE == "quasar": g = np.float32(1.0) / np.float32(g)
            if EXACT:
                v = np.stack([codes & 15, codes >> 4], axis=-1).reshape(r1 - r0, K // 64, 4, 16)
                qs = (v[..., :8] | (v[..., 8:] << 4)).astype(np.uint8)              # ggml: low = j, high = j + 8
                blk = np.concatenate([sc.reshape(r1 - r0, K // 64, 4), qs.reshape(r1 - r0, K // 64, 32)], axis=2)
                got = ref.nvfp4_ggml_blocks(blk.tobytes(), r1 - r0, K) * np.float64(g)
                assert np.array_equal(got, ref.nvfp4_published(codes, sc, np.float32(g))), (gname, r0, "nvfp4 repack not exact")
                gscale = np.float32(g)
                if gname.endswith(GDN_V): chunks.append(blk)
                else: fo.write(blk.tobytes())
                continue
            W = ref.nvfp4_published(codes, sc, np.float32(g))
        else:
            w8 = np.asarray(raw(base + ".weight")).reshape(N, K)[r0:r1]
            s = np.frombuffer(raw(base + ".weight_scale").tobytes(), np.float32)[0]
            if EXACT:
                W = ref.e4m3(w8); gscale = np.float32(s)
                assert np.array_equal(W.astype(np.float16).astype(np.float64), W), (gname, "e4m3 not exact in f16")
            else:
                W = ref.fp8_scaled(w8, s)
        chunks.append(W) if gname.endswith((".attn_gate.weight", ".attn_qkv.weight", ".ssm_out.weight")) else fo.write(W.astype(np.float16).tobytes())
    if chunks and kind == "nvfp4":
        # the same V-head tiling in ggml NVFP4 block space: rows stay whole; a 128-wide head = 2 blocks of 64 (ssm_out)
        B = np.concatenate(chunks, 0); chunks.clear(); P = VP
        if gname.endswith(".attn_gate.weight"): B = B.reshape(NVH, DV, K // 64, 36)[P].reshape(N, K // 64, 36)
        elif gname.endswith(".ssm_out.weight"): B = B.reshape(N, NVH, DV // 64, 36)[:, P].reshape(N, K // 64, 36)
        elif gname.endswith((".ssm_alpha.weight", ".ssm_beta.weight")): B = B[P]
        else: B = np.concatenate([B[:QK], B[QK:].reshape(NVH, DV, K // 64, 36)[P].reshape(NVH * DV, K // 64, 36)], 0)
        fo.write(B.tobytes())
    elif chunks:
        # GDN V-head order: the qwen35 GGUF converter tiles the 48 V heads (GGUF head i = HF head (i % 16) * 3 + i // 16,
        # 16 K heads x 3); found from the data (head-block cosine 1.0, layer 0) - in_proj_z rows, out_proj columns, and
        # the V rows of in_proj_qkv (q 16x128, k 16x128 unchanged)
        W = np.concatenate(chunks, 0); chunks.clear(); P = VP
        if gname.endswith(".attn_gate.weight"): W = W.reshape(NVH, DV, K)[P].reshape(N, K)
        elif gname.endswith(".ssm_out.weight"): W = W.reshape(N, NVH, DV)[:, P].reshape(N, K)
        else: W = np.concatenate([W[:QK], W[QK:].reshape(NVH, DV, K)[P].reshape(NVH * DV, K)], 0)
        fo.write(W.astype(np.float16).tobytes())
    fo.close()
    rows = np.sort(rng.choice(N, size=min(64, N), replace=False))
    if EXACT:
        open(os.path.join(OUT, gname[: -len(".weight")] + ".scale.bin"), "wb").write(np.float32(gscale).tobytes())
        if kind == "nvfp4":
            got = ref.nvfp4_ggml_blocks(np.fromfile(fn, np.uint8).reshape(N, K // 64 * 36)[rows].tobytes(), len(rows), K) * np.float64(gscale)
        else:
            got = np.fromfile(fn, np.float16).reshape(N, K)[rows].astype(np.float64) * np.float64(gscale)
    else:
        got = np.fromfile(fn, np.float16).reshape(N, K)[rows].astype(np.float64)
    want = gguf_rows(gname, rows)
    e = float(np.linalg.norm(got - want) / np.linalg.norm(want)); worst[kind] = max(worst.get(kind, 0), e)
    ok = e < BAR[kind]
    tid, tnm = (40, "NVFP4") if EXACT and kind == "nvfp4" else (1, "F16")
    print(json.dumps({"name": gname, "type": tnm, "type_id": tid, "dims": [K, N], "src": base, "kind": kind, "rel_vs_bf16": round(e, 4)}), flush=True)
    if EXACT:
        print(json.dumps({"name": gname[: -len(".weight")] + ".scale", "type": "F32", "type_id": 0, "dims": [1], "add": True,
                          "value": float(gscale)}), flush=True)
    if not ok: sys.exit(f"MAPPING FAIL {gname} <- {base}: rel {e:.3f} >= {BAR[kind]}")
print(f"# done; worst rel vs the BF16 GGUF: {worst}", file=sys.stderr)
