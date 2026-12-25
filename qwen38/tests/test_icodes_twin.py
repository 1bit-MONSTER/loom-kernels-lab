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
"""cl-nvfp4 M4(b): NVFP4 twins of the Quark card's q8-activation GEMVs (dot4i chains split per 16-half) vs an exact oracle
(dequantized q8 activations x ref NVFP4 weights, f64), on nvidia/Qwen3.8-27B-NVFP4 layer 0: gate_proj (K=5120) and
down_proj (K=17408), rows 0-511. Activations: the card's q8 layout (g_quant_q8 model from inkling2/tests).
usage: test_icodes_twin.py <loom-run> <card llm.loom>"""
import json, os, re, struct, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R0 = os.path.dirname(H)
sys.path.insert(0, os.path.join(R0, "native")); sys.path.insert(0, os.path.join(R0, "inkling2", "tests"))
import harness, ref  # noqa: E402
from test_nvfp4_dn import quant_q8  # noqa: E402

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
loom_run, card = sys.argv[1], sys.argv[2]; G = np.random.default_rng(91); fails = 0
CASES = [("gate_proj", 5120, ["g_mv_mxfp4s_k5120_q8_r4", "g_mv_mxfp4s_k5120_t16_q8"]), ("down_proj", 17408, ["g_mv_mxfp4s_k17408_q8_r8"])]
for proj, K, kernels in CASES:
    NR = 512; pre = f"model.language_model.layers.0.mlp.{proj}."
    codes = np.frombuffer(tensor(pre + "weight", NR * K // 2), np.uint8).reshape(NR, K // 2)
    scales = np.frombuffer(tensor(pre + "weight_scale", NR * K // 16), np.uint8).reshape(NR, K // 16)
    g2 = struct.unpack("<f", tensor(pre + "weight_scale_2"))[0]
    W = ref.nvfp4_published(codes, scales, np.float32(g2))
    with tempfile.TemporaryDirectory() as td:
        kf = os.path.join(td, "k.loom")
        subprocess.run([sys.executable, os.path.join(H, "gen_nvfp4_from_mxfp4s.py"), card, kf] + kernels, check=True, capture_output=True)
        src = open(kf).read()
        for src_name in kernels:
            name = src_name.replace("_mxfp4s_", "_nvfp4p_")
            kt = re.search(r'(?ms)export\("' + name + r'"\).*?\} launch', src).group(0)
            rp = int(re.search(r"%rows_per = index\.constant (\d+)", kt).group(1)); tg = int(re.search(r"%tg = index\.constant (\d+)", kt).group(1))
            T = max(tg, 2)
            x = (G.standard_normal((T, K)) * G.uniform(0.05, 1.5, (T, 1))).astype(np.float32)
            xq, q, da = quant_q8(x)
            xdq = (q.reshape(T, K // 32, 32).astype(np.float64) * da[:, :, None]).reshape(T, K)
            out = harness.run_kernel(loom_run, kf, name, ((T + tg - 1) // tg, NR // rp, 1), [("i32", NR), ("i32", T), ("i32", 0)],
                                     [xq, codes, scales, np.array([g2], np.float32), np.zeros(T * NR, np.float32)], {4: np.float32})
            y = out[4].astype(np.float64).reshape(T, NR)
            e = harness.score(y, xdq @ W.T); ok = e < 2e-6; fails += not ok
            print(f"{name} (rows/WG {rp}, tokens/WG {tg}) {proj} K={K} rows 0-{NR - 1} T={T}: {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_icodes_twin:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
