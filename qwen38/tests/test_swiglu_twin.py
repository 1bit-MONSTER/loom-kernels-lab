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
"""cl-nvfp4 M4(b): fused gate+up SwiGLU NVFP4 prefill GEMM (qwen38 swiglu_twin) vs f64 on nvidia/Qwen3.8-27B-NVFP4 layer 0:
y[r][i] = silu(inv[r] gs_g W_g[i].x16[r]) * inv[r] gs_u W_u[i].x16[r], gate/up = mlp.gate_proj / up_proj rows 0-511 (own globals).
Bar 1e-5 (siluf<afn>). usage: test_swiglu_twin.py <loom-run> <card llm.loom> <suffix>... (swiglu_rdna4 swiglu_m128_rdna4 | swiglu swiglu_m128)"""
import json, os, re, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(H), "native"))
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
    h, base = heads[shard]; a, b = h[name]["data_offsets"]; return rng(u, base + a, nbytes or (b - a))
loom_run, card, sufs = sys.argv[1], sys.argv[2], sys.argv[3:]; G = np.random.default_rng(111); fails = 0
K, NR = 5120, 512
def load(proj):
    pre = f"model.language_model.layers.0.mlp.{proj}."
    c = np.frombuffer(tensor(pre + "weight", NR * K // 2), np.uint8).reshape(NR, K // 2)
    s = np.frombuffer(tensor(pre + "weight_scale", NR * K // 16), np.uint8).reshape(NR, K // 16)
    g = struct.unpack("<f", tensor(pre + "weight_scale_2"))[0]
    return c, s, np.float32(g), ref.nvfp4_published(c, s, 1.0)
cg, sg, gg, Wg = load("gate_proj"); cu, su, gu, Wu = load("up_proj")
print(f"gate weight_scale_2 {gg:.6g}, up weight_scale_2 {gu:.6g}")
silu = lambda z: z / (1 + np.exp(-z))
with tempfile.TemporaryDirectory() as td:
    kf = os.path.join(td, "k.loom")
    subprocess.run([sys.executable, os.path.join(H, "gen_nvfp4_from_mxfp4s.py"), card, kf] + [f"g_gemm_q4_0_{s}" for s in sufs], check=True, capture_output=True)
    src = open(kf).read()
    for s in sufs:
        name = f"g_gemm_nvfp4p_{s}"
        kt = re.search(r'(?ms)export\("' + name + r'"\).*?\} launch', src).group(0)
        cs = dict(re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
        rt = int(cs[re.search(r"%row_tiles = index\.div %rows, %(\w+)", kt).group(1)]); ot = int(cs[re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])
        R = 2 * rt
        x = (G.standard_normal((R, K)) * 0.3).astype(np.float16); inv = G.uniform(0.5, 2.0, R).astype(np.float32)
        sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
        out = harness.run_kernel(loom_run, kf, name, (NR // ot, R // rt, 1), [("i32", R), ("i32", K), ("i32", NR)],
                                 [x, sc, cg, cu, sg, su, np.array([gg, gu], np.float32), np.zeros(R * NR, np.float32)], {7: np.float32})
        y = out[7].astype(np.float64).reshape(R, NR); xd = x.astype(np.float64)
        want = silu((xd @ Wg.T) * inv[:, None] * gg) * (xd @ Wu.T) * inv[:, None] * gu
        e = harness.score(y, want); ok = e < 1e-5; fails += not ok
        print(f"{name} tiles {rt}x{ot} rows={R}: {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_swiglu_twin:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
