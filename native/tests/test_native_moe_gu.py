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
"""cl-nvfp4 M3: fused MoE gate/up g_moe_gu{act}{layout}_{fmt}_k2304_r{R} (native/gen_native_moe.py) vs f64, on Inkling-2-Mini's
published experts 0-3 (w13, N = 2I = 2304, K = 2304): NVFP4 layer 0 and MXFP8 layer 20 in Inkling's own layout
(interleaved gate 2i / up 2i+1, SITU), and the same real rows re-ordered into the concatenated layout with SwiGLU.
Activation uses the card's logisticf<afn>, so the bar is 1e-5 relative. usage: test_native_moe_gu.py <loom-run>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
def rng(a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout
sig = lambda z: 1 / (1 + np.exp(-z))
ACT = {"situ": lambda g, u: 4 * np.tanh(g / 4) * sig(g) * 25 * np.tanh(u / 25), "silu": lambda g, u: g * sig(g) * u}
loom_run = sys.argv[1]; G = np.random.default_rng(41); fails = 0
n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
off = lambda L, x: base + HD[f"model.llm.layers.{L}.mlp.experts.{x}"]["data_offsets"][0]
E, N2, K, I, TOPK = 4, 2304, 2304, 1152, 2
for fmt, L in (("nvpub", 0), ("mxe4m3", 20)):
    cb = K // 2 if fmt == "nvpub" else K; sb = K // 16 if fmt == "nvpub" else K // 32
    codes = np.frombuffer(rng(off(L, "w13_weight"), E * N2 * cb), np.uint8).reshape(E, N2, cb)
    scales = np.frombuffer(rng(off(L, "w13_weight_scale"), E * N2 * sb), np.uint8).reshape(E, N2, sb)
    if fmt == "nvpub":
        amax = np.frombuffer(rng(off(L, "w13_weight_amax"), 4 * E), np.float32)
        den = struct.unpack("<f", rng(off(L, "w13_weight_outer_scale_denominator"), 4))[0]
        glob = (amax / np.float32(den)).astype(np.float32)
        W = np.stack([ref.nvfp4_published(codes[e], scales[e], glob[e]) for e in range(E)])
    else:
        glob = np.ones(E, np.float32); W = np.stack([ref.mxfp8(codes[e], scales[e]) for e in range(E)])
    for act, lay in (("situ", "inter"), ("silu", "concat")):
        if lay == "inter":
            c, s_, Wg, Wu = codes, scales, W[:, 0::2], W[:, 1::2]
        else:   # same real rows, concatenated: gate rows (even) first, then up rows (odd)
            perm = np.concatenate([np.arange(0, N2, 2), np.arange(1, N2, 2)])
            c, s_ = np.ascontiguousarray(codes[:, perm]), np.ascontiguousarray(scales[:, perm]); Wg, Wu = W[:, 0::2], W[:, 1::2]
        T, R = 6, 4; A = T * TOPK
        ids = G.integers(0, E, A).astype(np.int32)
        x = (G.standard_normal((T, K)) * G.uniform(0.05, 2.0, (T, 1))).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            kf = os.path.join(td, "k.loom")
            subprocess.run([sys.executable, os.path.join(H, "gen_native_moe.py"), kf, fmt, f"gu:{act}:{lay}", f"{K}r{R}"], check=True, capture_output=True)
            name = f"g_moe_gu{act}{lay}_{fmt}_k{K}_r{R}"
            out = harness.run_kernel(loom_run, kf, name, (A, I // R, 1), [("i32", I), ("i32", A), ("i32", TOPK)],
                                     [ids, x, c, s_, glob, np.zeros(A * I, np.float32)], {5: np.float32})
        y = out[5].astype(np.float64).reshape(A, I)
        xd = x.astype(np.float64)
        want = np.stack([ACT[act](Wg[ids[a]] @ xd[a // TOPK], Wu[ids[a]] @ xd[a // TOPK]) for a in range(A)])
        e = harness.score(y, want); ok = e < 1e-5; fails += not ok
        print(f"{name} L{L} experts 0-3 T={T} topk={TOPK}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_native_moe_gu:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
