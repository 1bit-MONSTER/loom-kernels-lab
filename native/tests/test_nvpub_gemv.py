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
"""cl-nvfp4 M1: g_mv_nvpub_k{K}_r1 (native/gen_nvpub_gemv.py) vs ref.nvfp4_published + f64 matmul.
Real data: Inkling-2-Mini layer-0 expert-0 w2 (K=1152) and w13 (K=2304), published bytes by HTTP range read.
Synthetic: K=4096 random codes and EVERY scale byte value (incl. 0x7F NaN -> the card helper's 0 and subnormals).
usage: test_nvpub_gemv.py <loom-run>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
loom_run = sys.argv[1]
rng_ = np.random.default_rng(11)


def rng(a, n):
    return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout


def oracle(codes, scales, glob, x):
    sc = scales.copy(); w = ref.nvfp4_published(codes, sc, glob)
    w = np.where(np.isnan(w), 0.0, w)           # the kernel maps E4M3 0x7F (NaN) to 0, as the card's helper
    return x.astype(np.float64) @ w.T


def run(K, codes, scales, glob, T, R=1):
    N = codes.shape[0]
    x = (rng_.standard_normal((T, K)) * rng_.uniform(0.01, 3.0, (T, 1))).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        kf = os.path.join(td, "k.loom")
        subprocess.run([sys.executable, os.path.join(H, "gen_nvpub_gemv.py"), kf, f"{K}r{R}"], check=True, capture_output=True)
        out = harness.run_kernel(loom_run, kf, f"g_mv_nvpub_k{K}_r{R}", (T, N // R, 1), [("i32", N), ("i32", T)],
                                 [x, codes, scales, np.array([glob], np.float32), np.zeros(T * N, np.float32)], {4: np.float32})
    y = out[4].astype(np.float64).reshape(T, N)
    return harness.score(y, oracle(codes, scales, np.float32(glob), x))


fails = 0
n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
def t(name): return HD[f"model.llm.layers.0.mlp.experts.{name}"]
amax = struct.unpack("<f", rng(base + t("w2_weight_amax")["data_offsets"][0], 4))[0]
den = struct.unpack("<f", rng(base + t("w2_weight_outer_scale_denominator")["data_offsets"][0], 4))[0]
for name, K in (("w2", 1152), ("w13", 2304)):
    N = 2304
    codes = np.frombuffer(rng(base + t(f"{name}_weight")["data_offsets"][0], N * K // 2), np.uint8).reshape(N, K // 2)
    scales = np.frombuffer(rng(base + t(f"{name}_weight_scale")["data_offsets"][0], N * K // 16), np.uint8).reshape(N, K // 16)
    am = struct.unpack("<f", rng(base + t(f"{name}_weight_amax")["data_offsets"][0], 4))[0]
    for T, R in ((1, 1), (4, 1), (1, 4), (4, 8)):
        e = run(K, codes, scales, np.float32(am / den), T, R)
        ok = e < 2e-6; fails += not ok
        print(f"published L0 e0 {name} K={K} N={N} T={T} R={R}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
K, N = 4096, 256
codes = rng_.integers(0, 256, (N, K // 2), dtype=np.uint8)
scales = np.resize(np.arange(256, dtype=np.uint8), N * K // 16).reshape(N, K // 16) & 0x7F   # every E4M3 positive byte
for R in (1, 8):
    e = run(K, codes, scales, np.float32(1.0), 3, R)
    ok = e < 2e-6; fails += not ok
    print(f"synthetic K={K} N={N} T=3 R={R} (all scale bytes incl. 0x7F + subnormals): max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_nvpub_gemv:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
