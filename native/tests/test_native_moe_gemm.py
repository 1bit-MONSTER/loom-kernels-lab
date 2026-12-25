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
"""cl-nvfp4 M3: MoE prefill GEMMs from native/gen_native_moe_gemm.py vs f64, on Inkling-2-Mini's PUBLISHED experts 0-3:
  gdn (down, K=1152 -> N=2304) and ggu (gate/up interleaved + SITU, K=2304 -> I=1152), NVFP4 (layer 0, per-expert global)
  and MXFP8 (layer 20, SREF from choose_sref). Tiles of 128 rows (expert, live) as the card's bucket produces them.
  Bars as inkling2/tests (f16 output): max|d|/max|ref| < 1e-3 (gdn) / 2e-3 (ggu, afn logistic) and >= 98 % of the
  outputs f16-equal to the rounded oracle (gdn).
usage: test_native_moe_gemm.py <loom-run> <card llm.loom> [m128i]"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref, gen_mx_gemm  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
def rng(a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout
sig = lambda z: 1 / (1 + np.exp(-z)); situ = lambda g, u: 4 * np.tanh(g / 4) * sig(g) * 25 * np.tanh(u / 25)
loom_run, card = sys.argv[1], sys.argv[2]; var = sys.argv[3] if len(sys.argv) > 3 else "m128i"
G = np.random.default_rng(51); fails = 0
n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
off = lambda L, x: base + HD[f"model.llm.layers.{L}.mlp.experts.{x}"]["data_offsets"][0]
E = 4


def expert_tensors(fmt, L, name, N, K):
    cb = K // 2 if fmt == "nvpub" else K; sb = K // 16 if fmt == "nvpub" else K // 32
    c = np.frombuffer(rng(off(L, f"{name}_weight"), E * N * cb), np.uint8).reshape(E, N, cb)
    s = np.frombuffer(rng(off(L, f"{name}_weight_scale"), E * N * sb), np.uint8).reshape(E, N, sb)
    if fmt == "nvpub":
        amax = np.frombuffer(rng(off(L, f"{name}_weight_amax"), 4 * E), np.float32)
        den = struct.unpack("<f", rng(off(L, f"{name}_weight_outer_scale_denominator"), 4))[0]
        g = (amax / np.float32(den)).astype(np.float32); W = np.stack([ref.nvfp4_published(c[e], s[e], g[e]) for e in range(E)]); sref = 0
    else:
        g = np.ones(E, np.float32); W = np.stack([ref.mxfp8(c[e], s[e]) for e in range(E)]); sref = gen_mx_gemm.choose_sref(s, "e4m3")
    return c, s, g, W, sref


TILE = 64 if var == "s64i" else 128   # s64i: 64-row tiles + split_meta [base row, tiles] (the card's split path)


def tile_list(assign_by_expert):
    tiles, rowmap = [], []
    for e, a in assign_by_expert:
        for i0 in range(0, len(a), TILE):
            ch = a[i0:i0 + TILE]; tiles.append((e, len(ch))); rowmap += ch + [-1] * (TILE - len(ch))
    return tiles, rowmap


def out_tile(kf, name):
    import re as _re
    kt = _re.search(r'(?ms)export\("' + name + r'"\).*?\} launch', open(kf).read()).group(0)
    cs = dict(_re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
    return int(cs[_re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])


def extra(tiles):
    return [np.array([0, len(tiles)], np.int32)] if var == "s64i" else []


def gen(fmt, sref, names):
    td = tempfile.mkdtemp(); kf = os.path.join(td, "k.loom")
    subprocess.run([sys.executable, os.path.join(H, "gen_native_moe_gemm.py"), card, kf, fmt, "inter", str(sref)] + names, check=True, capture_output=True)
    return kf


for fmt, L in (("nvpub", 0), ("mxe4m3", 20)):
    # down: K=1152 -> N=2304
    K, N = 1152, 2304
    c, s, g, W, sref = expert_tensors(fmt, L, "w2", N, K)
    tiles = [(1, TILE), (3, TILE - 28), (0, 37)]; R = TILE * len(tiles)
    x = (G.standard_normal((R, K)) * 0.5).astype(np.float16); inv = G.uniform(0.5, 2.0, R).astype(np.float32)
    sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
    kf = gen(fmt, sref, [f"g_moe_gdn_q8_0_f16o_k1152_{var}"])
    nm = f"g_moe_gdn_{fmt}_f16o_k1152_{var}"; bufs = [np.array(tiles, np.int32)] + extra(tiles) + [np.zeros(R, np.int32), x, sc, c, s] + ([g] if fmt == "nvpub" else []) + [np.zeros(R * N, np.float16)]
    out = harness.run_kernel(loom_run, kf, nm, (N // out_tile(kf, nm), R // TILE, 1), [("i32", R), ("i32", K), ("i32", N), ("i32", R)],
                             bufs, {len(bufs) - 1: np.float16})
    y = out[len(bufs) - 1].astype(np.float64).reshape(R, N); worst, share = 0.0, 1.0
    for t, (e, live) in enumerate(tiles):
        rows = slice(TILE * t, TILE * t + live)
        want = (x[rows].astype(np.float64) @ W[e].T) * inv[rows, None]
        worst = max(worst, np.abs(y[rows] - want).max() / np.abs(want).max())
        share = min(share, (y[rows] == want.astype(np.float16).astype(np.float64)).mean())
    ok = worst < 1e-3 and share > 0.98; fails += not ok
    print(f"gdn {fmt} L{L} {var} tiles {tiles}: max|d|/max|ref| {worst:.2e}, f16-equal >= {share*100:.2f} % {'PASS' if ok else 'FAIL'}")
    # gate/up: K=2304 -> I=1152 (w13 = 2I rows, published interleaved) + SITU
    K, I, SLOTS, T = 2304, 1152, 8, 40
    c, s, g, W, sref = expert_tensors(fmt, L, "w13", 2 * I, K)
    ids = G.integers(0, E, (T, SLOTS))
    tiles, rowmap = tile_list([(e, [t * SLOTS + j for t in range(T) for j in range(SLOTS) if ids[t, j] == e]) for e in range(E)])
    R = TILE * len(tiles)
    x = (G.standard_normal((T, K)) * 0.5).astype(np.float16); inv = G.uniform(0.5, 2.0, T).astype(np.float32)
    sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
    kf = gen(fmt, sref, [f"g_moe_ggu_q8_0_fused_f16o_k2304_{var}"])
    nm = f"g_moe_ggu_{fmt}_inter_fused_f16o_k2304_{var}"
    bufs = [np.array(tiles, np.int32)] + extra(tiles) + [np.array(rowmap, np.int32), x, sc, c, c, s] + ([g] if fmt == "nvpub" else []) + [np.zeros(R * I, np.float16), np.zeros(R * 2, np.float32)]
    out = harness.run_kernel(loom_run, kf, nm, (I // out_tile(kf, nm), R // TILE, 1), [("i32", R), ("i32", K), ("i32", I), ("i32", T)], bufs, {len(bufs) - 2: np.float16})
    y = out[len(bufs) - 2].astype(np.float64).reshape(R, I); want = np.zeros((R, I)); live = np.array(rowmap) >= 0
    for i, a in enumerate(rowmap):
        if a < 0: continue
        h = (W[tiles[i // TILE][0]] @ x[a // SLOTS].astype(np.float64)) * inv[a // SLOTS]
        want[i] = situ(h[0::2], h[1::2])
    d = np.abs(y[live] - want[live]).max() / np.abs(want[live]).max(); ok = d < 2e-3; fails += not ok
    print(f"ggu {fmt} L{L} {var} T={T} rows={R}: max|d|/max|ref| {d:.2e} {'PASS' if ok else 'FAIL'}")
print("test_native_moe_gemm:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
