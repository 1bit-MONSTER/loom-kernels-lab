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
"""cl-nvfp4 M0: the harness reproduces inkling2's MXFP8 down-projection result (published L20 experts 0-3) through
native/harness.py + native/ref.py. usage: test_harness_mxfp8_dn.py <loom-run> <kernel .loom> <w.bin> <s.bin>"""
import os, sys
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

E, N, K, T = 4, 2304, 1152, 16
loom_run, kfile, wpath, spath = sys.argv[1:5]
w = np.fromfile(wpath, np.uint8); s = np.fromfile(spath, np.uint8)
rng = np.random.default_rng(5)
ids = rng.integers(0, E, T).astype(np.int32)
x = (rng.standard_normal((T, K)) * rng.uniform(0.01, 3.0, (T, 1))).astype(np.float32)
# the kernel's activation input = the card's q8 layout, built bit for bit by inkling2's g_quant_q8 model
sys.path.insert(0, os.path.join(os.path.dirname(H), "inkling2", "tests"))
from test_nvfp4_dn import quant_q8  # noqa: E402
xq, q, da = quant_q8(x)
out = harness.run_kernel(loom_run, kfile, "g_moe_dn_mxfp8_q8_k1152_r4", (T, N // 4, 1), [("i32", N), ("i32", T)],
                         [ids, xq, w, s, np.zeros(T * N, np.float32)], {4: np.float32})
y = out[4].astype(np.float64).reshape(T, N)
wd = [ref.mxfp8(w[e * N * K:(e + 1) * N * K].reshape(N, K), s[e * N * K // 32:(e + 1) * N * K // 32].reshape(N, K // 32)) for e in range(E)]
xdq = (q.reshape(T, K // 32, 32).astype(np.float64) * da[:, :, None]).reshape(T, K)
want = np.stack([wd[ids[t]] @ xdq[t] for t in range(T)])
e = harness.score(y, want); print(f"harness mxfp8 dn T={T}: max|d|/max|ref| {e:.2e}", "PASS" if e < 1e-5 else "FAIL")
sys.exit(0 if e < 1e-5 else 1)
