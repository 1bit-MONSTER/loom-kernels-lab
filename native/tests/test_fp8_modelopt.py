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
"""cl-nvfp4 M2/M4: FP8 PER-TENSOR as published by nvidia/Qwen3.8-27B-NVFP4 (modelopt: E4M3 weight + scalar weight_scale) on
the MX kernels with every E8M0 byte = 127 and the tensor scale as the global: GEMV (g_mv_mxe4m3) and, on gfx12 or gfx11,
the WMMA GEMM (g_gemm_mxe4m3_store*). Layer-3 self_attn.q_proj and layer-0 linear_attn.in_proj_qkv, first 512 rows.
usage: test_fp8_modelopt.py <loom-run> <card llm.loom> <gemm suffix e.g. store_rdna4|store>"""
import json, os, struct, subprocess, sys, tempfile, re
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import harness, ref, gen_mx_gemm  # noqa: E402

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
loom_run, card, gsuf = sys.argv[1:4]; G = np.random.default_rng(71); fails = 0
for name in ("model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.0.linear_attn.in_proj_qkv"):
    info = tensor(name + ".weight", 8)[1]; N, K = info["shape"]; NR = 512
    w = np.frombuffer(tensor(name + ".weight", NR * K)[0], np.uint8).reshape(NR, K)
    ws = struct.unpack("<f", tensor(name + ".weight_scale")[0])[0]
    print(f"{name}: {info['dtype']} {info['shape']}, weight_scale {ws:.6g}")
    W = ref.fp8_scaled(w, ws)
    s127 = np.full((NR, K // 32), 127, np.uint8)
    with tempfile.TemporaryDirectory() as td:
        kf = os.path.join(td, "k.loom")
        subprocess.run([sys.executable, os.path.join(H, "gen_mx_gemv.py"), kf, "e4m3", f"{K}r4"], check=True, capture_output=True)
        x = (G.standard_normal((2, K)) * 0.3).astype(np.float32)
        out = harness.run_kernel(loom_run, kf, f"g_mv_mxe4m3_k{K}_r4", (2, NR // 4, 1), [("i32", NR), ("i32", 2)],
                                 [x, w, s127, np.array([ws], np.float32), np.zeros(2 * NR, np.float32)], {4: np.float32})
        e = harness.score(out[4].astype(np.float64).reshape(2, NR), x.astype(np.float64) @ W.T); ok = e < 2e-6; fails += not ok
        print(f"  GEMV g_mv_mxe4m3_k{K}_r4: {e:.2e} {'PASS' if ok else 'FAIL'}")
        gk = os.path.join(td, "g.loom"); sref = gen_mx_gemm.choose_sref(s127, "e4m3")
        subprocess.run([sys.executable, os.path.join(H, "gen_mx_gemm.py"), card, gk, "e4m3", str(sref), f"g_gemm_q8_0_{gsuf}"], check=True, capture_output=True)
        kt = re.search(r'(?ms)export\("g_gemm_mxe4m3_' + gsuf + r'"\).*?\} launch', open(gk).read()).group(0)
        cs = dict(re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
        rt = int(cs[re.search(r"%row_tiles = index\.div %rows, %(\w+)", kt).group(1)]); ot = int(cs[re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])
        R = rt; xh = (G.standard_normal((R, K)) * 0.3).astype(np.float16); inv = G.uniform(0.5, 2, R).astype(np.float32)
        out = harness.run_kernel(loom_run, gk, f"g_gemm_mxe4m3_{gsuf}", (NR // ot, R // rt, 1), [("i32", R), ("i32", K), ("i32", NR)],
                                 [xh, np.stack([1 / inv, inv], 1).astype(np.float32), w, s127, np.array([ws], np.float32), np.zeros(R * NR, np.float32)], {5: np.float32})
        e = harness.score(out[5].astype(np.float64).reshape(R, NR), (xh.astype(np.float64) @ W.T) * inv[:, None]); ok = e < 1e-5; fails += not ok
        print(f"  GEMM g_gemm_mxe4m3_{gsuf} (SREF {sref}) rows={R}: {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_fp8_modelopt:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
