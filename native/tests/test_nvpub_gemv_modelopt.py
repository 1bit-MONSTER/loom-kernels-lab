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
"""cl-nvfp4 M1/M4: g_mv_nvpub on a SECOND publisher's NVFP4: nvidia/Qwen3.8-27B-NVFP4 (modelopt, scalar weight_scale_2),
layer-0 mlp down_proj (K = 17408 -> the >256-group strided path) and gate_proj (K = 5120), first 512 output rows,
vs ref.nvfp4_published + f64. usage: test_nvpub_gemv_modelopt.py <loom-run>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

REPO, REV = "nvidia/Qwen3.8-27B-NVFP4", "482ca0f3832238542f8f5295dde86b5f22711d80"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
def rng(u, a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", u], capture_output=True, check=True).stdout
idx = json.loads(subprocess.run(["curl", "-sfL", BASE + "model.safetensors.index.json"], capture_output=True, check=True).stdout)["weight_map"]
heads = {}
def tensor(name, nbytes=None):
    shard = idx[name]; u = BASE + shard
    if shard not in heads:
        n = struct.unpack("<Q", rng(u, 0, 8))[0]; heads[shard] = (json.loads(rng(u, 8, n)), 8 + n)
    h, base = heads[shard]; a, b = h[name]["data_offsets"]
    return rng(u, base + a, nbytes or (b - a)), h[name]
loom_run = sys.argv[1]; G = np.random.default_rng(61); fails = 0
for proj, K in (("down_proj", 17408), ("gate_proj", 5120)):
    pre = f"model.language_model.layers.0.mlp.{proj}."
    NR = 512
    cbytes, cinfo = tensor(pre + "weight", NR * K // 2); sbytes, sinfo = tensor(pre + "weight_scale", NR * K // 16)
    g2 = struct.unpack("<f", tensor(pre + "weight_scale_2")[0])[0]
    print(f"{proj}: weight {cinfo['dtype']} {cinfo['shape']}, weight_scale {sinfo['dtype']} {sinfo['shape']}, weight_scale_2 {g2:.6g}")
    codes = np.frombuffer(cbytes, np.uint8).reshape(NR, K // 2); scales = np.frombuffer(sbytes, np.uint8).reshape(NR, K // 16)
    W = ref.nvfp4_published(codes, scales, np.float32(g2))
    for T, R in ((1, 4), (3, 8)):
        x = (G.standard_normal((T, K)) * 0.3).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            kf = os.path.join(td, "k.loom")
            subprocess.run([sys.executable, os.path.join(H, "gen_nvpub_gemv.py"), kf, f"{K}r{R}"], check=True, capture_output=True)
            out = harness.run_kernel(loom_run, kf, f"g_mv_nvpub_k{K}_r{R}", (T, NR // R, 1), [("i32", NR), ("i32", T)],
                                     [x, codes, scales, np.array([g2], np.float32), np.zeros(T * NR, np.float32)], {4: np.float32})
        y = out[4].astype(np.float64).reshape(T, NR)
        e = harness.score(y, x.astype(np.float64) @ W.T); ok = e < 2e-6; fails += not ok
        print(f"  nvidia L0 {proj} K={K} rows 0-{NR - 1} T={T} R={R}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_nvpub_gemv_modelopt:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
