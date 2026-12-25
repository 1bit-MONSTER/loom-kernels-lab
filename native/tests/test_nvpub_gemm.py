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
"""cl-nvfp4 M1: g_gemm_nvpub_store* (native/gen_nvpub_gemm.py) vs ref.nvfp4_published + f64:
y[r][n] = inverse[r] * global * sum_k x16[r][k] * W[n][k], W = Inkling-2-Mini layer-0 expert-0 w13 AS PUBLISHED
(N=2304, K=2304; HTTP range read). Tile sizes from the kernel's launch config.
usage: test_nvpub_gemm.py <loom-run> <llm.loom of a loom-fun card> <kernel name>... (e.g. g_gemm_nvpub_store_m128_rdna4)"""
import json, os, re, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
def rng(a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout
loom_run, card_llm, names = sys.argv[1], sys.argv[2], sys.argv[3:]
n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
t = lambda x: base + HD[f"model.llm.layers.0.mlp.experts.{x}"]["data_offsets"][0]
N = K = 2304
codes = np.frombuffer(rng(t("w13_weight"), N * K // 2), np.uint8).reshape(N, K // 2)
scales = np.frombuffer(rng(t("w13_weight_scale"), N * K // 16), np.uint8).reshape(N, K // 16)
glob = np.float32(struct.unpack("<f", rng(t("w13_weight_amax"), 4))[0] / struct.unpack("<f", rng(t("w13_weight_outer_scale_denominator"), 4))[0])
W = ref.nvfp4_published(codes, scales, glob)
fails = 0
with tempfile.TemporaryDirectory() as td:
    kf = os.path.join(td, "g.loom")
    subprocess.run([sys.executable, os.path.join(H, "gen_nvpub_gemm.py"), card_llm, kf] + [x.replace("_nvpub_", "_q8_0_") for x in names], check=True, capture_output=True)
    src = open(kf).read()
    for kname in names:
        kt = re.search(r'(?ms)export\("' + kname + r'"\).*?\} launch', src).group(0)
        consts = dict(re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
        rt = int(consts[re.search(r"%row_tiles = index\.div %rows, %(\w+)", kt).group(1)])
        ot = int(consts[re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])
        for R in (rt, 2 * rt):
            r = np.random.default_rng(R)
            x = (r.standard_normal((R, K)) * 0.7).astype(np.float16)
            inv = r.uniform(0.5, 2.0, R).astype(np.float32)
            sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
            out = harness.run_kernel(loom_run, kf, kname, (N // ot, R // rt, 1), [("i32", R), ("i32", K), ("i32", N)],
                                     [x, sc, codes, scales, np.array([glob], np.float32), np.zeros(R * N, np.float32)], {5: np.float32})
            y = out[5].astype(np.float64).reshape(R, N)
            e = harness.score(y, (x.astype(np.float64) @ W.T) * inv[:, None])
            ok = e < 1e-5; fails += not ok
            print(f"{kname} rows={R} [{N}x{K}] tiles {rt}x{ot}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_nvpub_gemm:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
