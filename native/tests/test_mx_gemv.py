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
"""cl-nvfp4 M2: g_mv_mx{e4m3,e5m2}_k{K}_r{R} (native/gen_mx_gemv.py) vs ref.mxfp8 + f64.
Real: Inkling-2-Mini layer-20 expert-0 w13 (K=2304) and w2 (K=1152), MXFP8 as published (HTTP range read).
Synthetic: every finite fp8 byte (E4M3 and E5M2) and E8M0 scales 0..254 (incl. the e = 0 subnormal power).
NaN probe: one OCP E4M3 NaN byte (0x7F) must give a NaN output (shows Loom's f8E4M3 is the OCP 'FN' encoding).
usage: test_mx_gemv.py <loom-run>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
def rng(a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout
loom_run = sys.argv[1]; R_ = np.random.default_rng(3); fails = 0


def run(fmt, K, codes, scales, T, R):
    N = codes.shape[0]
    x = (R_.standard_normal((T, K)) * R_.uniform(0.01, 3.0, (T, 1))).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        kf = os.path.join(td, "k.loom")
        subprocess.run([sys.executable, os.path.join(H, "gen_mx_gemv.py"), kf, fmt, f"{K}r{R}"], check=True, capture_output=True)
        out = harness.run_kernel(loom_run, kf, f"g_mv_mx{fmt}_k{K}_r{R}", (T, N // R, 1), [("i32", N), ("i32", T)],
                                 [x, codes, scales, np.array([1.0], np.float32), np.zeros(T * N, np.float32)], {4: np.float32})
    return out[4].astype(np.float64).reshape(T, N), x


def check(label, fmt, K, codes, scales, T, R):
    global fails
    y, x = run(fmt, K, codes, scales, T, R)
    want = x.astype(np.float64) @ ref.mxfp8(codes, scales, fmt).T
    e = harness.score(y, want); ok = e < 2e-6; fails += not ok
    print(f"{label} {fmt} K={K} N={codes.shape[0]} T={T} R={R}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")


n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
t = lambda x: base + HD[f"model.llm.layers.20.mlp.experts.{x}"]["data_offsets"][0]
for name, K in (("w13", 2304), ("w2", 1152)):
    N = 2304
    codes = np.frombuffer(rng(t(f"{name}_weight"), N * K), np.uint8).reshape(N, K)
    scales = np.frombuffer(rng(t(f"{name}_weight_scale"), N * K // 32), np.uint8).reshape(N, K // 32)
    for T, R in ((1, 1), (4, 8)):
        check(f"published L20 e0 {name}", "e4m3", K, codes, scales, T, R)
K, N = 4096, 256
for fmt, bad in (("e4m3", {0x7F, 0xFF}), ("e5m2", set(range(0x7C, 0x80)) | set(range(0xFC, 0x100)))):
    ok_bytes = np.array([b for b in range(256) if b not in bad], np.uint8)
    codes = np.resize(R_.permutation(ok_bytes), N * K).reshape(N, K)
    scales = np.resize(np.arange(255, dtype=np.uint8), N * K // 32).reshape(N, K // 32)
    sc = scales.copy(); sc[:] = np.clip(sc, 100, 140) if fmt == "e5m2" else np.clip(sc, 110, 140)   # keep products finite in f32
    check("synthetic all finite fp8 bytes", fmt, K, codes, sc, 2, 8)
    sz = np.zeros((N, K // 32), np.uint8); sz[:, ::2] = 0; sz[:, 1::2] = 1
    cz = np.full((N, K), 0x38, np.uint8) if fmt == "e4m3" else np.full((N, K), 0x3C, np.uint8)   # 1.0
    check("synthetic E8M0 e=0/1 (2^-127, 2^-126)", fmt, K, cz, sz, 1, 1)
codes = np.full((8, 1152), 0x38, np.uint8); codes[3, 7] = 0x7F
y, _ = run("e4m3", 1152, codes, np.full((8, 36), 127, np.uint8), 1, 1)
nan_ok = bool(np.isnan(y[0, 3])) and np.isfinite(np.delete(y[0], 3)).all(); fails += not nan_ok
print("NaN probe (E4M3 0x7F is OCP NaN, only row 3 NaN):", "PASS" if nan_ok else f"FAIL {y[0, :8]}")
print("test_mx_gemv:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
