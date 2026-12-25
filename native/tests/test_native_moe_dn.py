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
"""cl-nvfp4 M3: g_moe_dn_{nvpub,mxe4m3}_k1152_r{R} (native/gen_native_moe.py) vs ref + f64, on Inkling-2-Mini's published
experts 0-3: layer-0 w2 (NVFP4, per-expert global amax[e]/denominator) and layer-20 w2 (MXFP8). Random expert ids.
usage: test_native_moe_dn.py <loom-run>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
def rng(a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout
loom_run = sys.argv[1]; g = np.random.default_rng(31); fails = 0
n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
off = lambda L, x: base + HD[f"model.llm.layers.{L}.mlp.experts.{x}"]["data_offsets"][0]
E, N, K = 4, 2304, 1152
for fmt, L in (("nvpub", 0), ("mxe4m3", 20)):
    cb = K // 2 if fmt == "nvpub" else K; sb = K // 16 if fmt == "nvpub" else K // 32
    codes = np.frombuffer(rng(off(L, "w2_weight"), E * N * cb), np.uint8).reshape(E, N, cb)
    scales = np.frombuffer(rng(off(L, "w2_weight_scale"), E * N * sb), np.uint8).reshape(E, N, sb)
    if fmt == "nvpub":
        amax = np.frombuffer(rng(off(L, "w2_weight_amax"), 4 * E), np.float32)
        den = struct.unpack("<f", rng(off(L, "w2_weight_outer_scale_denominator"), 4))[0]
        glob = (amax / np.float32(den)).astype(np.float32)
        W = [ref.nvfp4_published(codes[e], scales[e], glob[e]) for e in range(E)]
    else:
        glob = np.ones(E, np.float32); W = [ref.mxfp8(codes[e], scales[e]) for e in range(E)]
    for A, R in ((8, 4), (24, 8)):
        ids = g.integers(0, E, A).astype(np.int32)
        x = (g.standard_normal((A, K)) * g.uniform(0.01, 3.0, (A, 1))).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            kf = os.path.join(td, "k.loom")
            subprocess.run([sys.executable, os.path.join(H, "gen_native_moe.py"), kf, fmt, "dn", f"{K}r{R}"], check=True, capture_output=True)
            out = harness.run_kernel(loom_run, kf, f"g_moe_dn_{fmt}_k{K}_r{R}", (A, N // R, 1), [("i32", N), ("i32", A)],
                                     [ids, x, codes, scales, glob, np.zeros(A * N, np.float32)], {5: np.float32})
        y = out[5].astype(np.float64).reshape(A, N)
        want = np.stack([W[ids[a]] @ x[a].astype(np.float64) for a in range(A)])
        e = harness.score(y, want); ok = e < 2e-6; fails += not ok
        print(f"{fmt} L{L} w2 experts 0-3 A={A} R={R} ids={np.bincount(ids, minlength=E).tolist()}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_native_moe_dn:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
