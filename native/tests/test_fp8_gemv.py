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
"""cl-nvfp4 M2: FP8 (modelopt / compressed-tensors) on the MX GEMV kernels, vs ref.fp8_scaled + f64.
  per-tensor:  g_mv_mx{fmt}_k{K}_r{R} with every E8M0 byte = 127 (2^0) and the tensor scale as the global
  per-channel: g_mv_mx{fmt}pc_k{K}_r{R} with the [N] channel scales as the global buffer
Synthetic every-finite-byte weights (real FP8 checkpoints come with the sweep list). usage: test_fp8_gemv.py <loom-run>"""
import os, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

loom_run = sys.argv[1]; g = np.random.default_rng(21); fails = 0
for fmt, bad in (("e4m3", {0x7F, 0xFF}), ("e5m2", {b for b in range(256) if (b & 0x7C) == 0x7C})):
    N, K, T, R = 512, 2304, 3, 4
    ok_b = np.array([b for b in range(256) if b not in bad], np.uint8)
    codes = g.choice(ok_b, (N, K)).astype(np.uint8)
    x = (g.standard_normal((T, K)) * 0.5).astype(np.float32)
    for pc in (False, True):
        scale = (g.uniform(0.001, 0.02, N) if pc else np.array([0.0137])).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            kf = os.path.join(td, "k.loom")
            subprocess.run([sys.executable, os.path.join(H, "gen_mx_gemv.py"), kf, fmt] + (["pc"] if pc else []) + [f"{K}r{R}"], check=True, capture_output=True)
            name = f"g_mv_mx{fmt}{'pc' if pc else ''}_k{K}_r{R}"
            out = harness.run_kernel(loom_run, kf, name, (T, N // R, 1), [("i32", N), ("i32", T)],
                                     [x, codes, np.full((N, K // 32), 127, np.uint8), scale, np.zeros(T * N, np.float32)], {4: np.float32})
        y = out[4].astype(np.float64).reshape(T, N)
        want = x.astype(np.float64) @ ref.fp8_scaled(codes, scale if pc else scale[0], fmt).T
        e = harness.score(y, want); ok = e < 2e-6; fails += not ok
        print(f"FP8 {fmt} {'per-channel' if pc else 'per-tensor'} {name} N={N} K={K} T={T}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_fp8_gemv:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
