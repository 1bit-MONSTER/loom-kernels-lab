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
"""cl-nvfp4 M2: g_gemm_mx{fmt}_store* (native/gen_mx_gemm.py) vs ref.mxfp8 + f64:
y[r][n] = inverse[r] * sum_k x16[r][k] * W[n][k]. Real: Inkling-2-Mini L20 expert-0 w13 MXFP8 as published (2304x2304),
SREF from choose_sref on its own scale bytes. Synthetic: E5M2 with a spread of scale bytes.
usage: test_mx_gemm.py <loom-run> <llm.loom of a loom-fun card> <kernel suffix>... (e.g. store_rdna4 store_m128_rdna4)"""
import json, os, re, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref, gen_mx_gemm  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
def rng(a, n): return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", PUB], capture_output=True, check=True).stdout
loom_run, card_llm, sufs = sys.argv[1], sys.argv[2], sys.argv[3:]
fails = 0



def run(fmt, codes, scales, label):
    global fails
    N, K = codes.shape
    sref = gen_mx_gemm.choose_sref(scales, fmt)
    W = ref.mxfp8(codes, scales, fmt)
    with tempfile.TemporaryDirectory() as td:
        kf = os.path.join(td, "g.loom")
        subprocess.run([sys.executable, os.path.join(H, "gen_mx_gemm.py"), card_llm, kf, fmt, str(sref)] + [f"g_gemm_q8_0_{s}" for s in sufs], check=True, capture_output=True)
        src = open(kf).read()
        for s in sufs:
            kname = f"g_gemm_mx{fmt}_{s}"
            kt = re.search(r'(?ms)export\("' + kname + r'"\).*?\} launch', src).group(0)
            consts = dict(re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
            rt = int(consts[re.search(r"%row_tiles = index\.div %rows, %(\w+)", kt).group(1)])
            ot = int(consts[re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])
            r = np.random.default_rng(rt)
            R = 2 * rt
            x = (r.standard_normal((R, K)) * 0.7).astype(np.float16)
            inv = r.uniform(0.5, 2.0, R).astype(np.float32)
            sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
            out = harness.run_kernel(loom_run, kf, kname, (N // ot, R // rt, 1), [("i32", R), ("i32", K), ("i32", N)],
                                     [x, sc, codes, scales, np.array([1.0], np.float32), np.zeros(R * N, np.float32)], {5: np.float32})
            y = out[5].astype(np.float64).reshape(R, N)
            e = harness.score(y, (x.astype(np.float64) @ W.T) * inv[:, None])
            ok = e < 1e-5; fails += not ok
            print(f"{label} {kname} SREF={sref} rows={R} [{N}x{K}] tiles {rt}x{ot}: max|d|/max|ref| {e:.2e} {'PASS' if ok else 'FAIL'}")


n = struct.unpack("<Q", rng(0, 8))[0]; HD = json.loads(rng(8, n)); base = 8 + n
t = lambda x: base + HD[f"model.llm.layers.20.mlp.experts.{x}"]["data_offsets"][0]
N = K = 2304
codes = np.frombuffer(rng(t("w13_weight"), N * K), np.uint8).reshape(N, K)
scales = np.frombuffer(rng(t("w13_weight_scale"), N * K // 32), np.uint8).reshape(N, K // 32)
run("e4m3", codes, scales, "published L20 e0 w13")
g = np.random.default_rng(9)
ok_b = np.array([b for b in range(256) if (b & 0x7C) != 0x7C], np.uint8)
c5 = g.choice(ok_b, (512, 2048)).astype(np.uint8)
try:   # E5M2 spans nearly all of f16: a spread of scale bytes cannot stay f16-exact -> must be refused, not rounded
    gen_mx_gemm.choose_sref(g.integers(118, 128, (512, 64)), "e5m2"); print("e5m2 wide-spread refusal: FAIL (accepted)"); fails += 1
except ValueError as ex:
    print("e5m2 wide-spread refusal: PASS (", ex, ")")
run("e5m2", c5, np.full((512, 64), 124, np.uint8), "synthetic uniform-scale")
print("test_mx_gemm:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
