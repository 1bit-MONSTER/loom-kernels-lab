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
"""cl-nvfp4 M4(b): card-ABI FP8 per-tensor GEMVs (qwen38/gen_card_fp8.py) vs f64 on nvidia/Qwen3.8-27B-NVFP4 layer-3
self_attn.q_proj (E4M3 [12288, 5120], scalar weight_scale bound as %ws like a launch), rows 0-511; f32 and q8 ABIs,
accumulate=0 and =1 (y += ...). usage: test_card_fp8.py <loom-run> <card llm.loom>"""
import json, os, struct, subprocess, sys, tempfile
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
loom_run, card = sys.argv[1], sys.argv[2]; G = np.random.default_rng(131); fails = 0
K, NR = 5120, 512; pre = "model.language_model.layers.3.self_attn.q_proj."
w = np.frombuffer(tensor(pre + "weight", NR * K), np.uint8).reshape(NR, K)
wsb = tensor(pre + "weight_scale"); ws = struct.unpack("<f", wsb)[0]
W = ref.fp8_scaled(w, ws)
with tempfile.TemporaryDirectory() as td:
    kf = os.path.join(td, "k.loom")
    subprocess.run([sys.executable, os.path.join(H, "gen_card_fp8.py"), card, kf, "q8:5120:4", "f32:5120:1", "f32:5120:8"], check=True, capture_output=True)
    for abi, R in (("q8", 4), ("f32", 1), ("f32", 8)):
        for acc in (0, 1):
            T = 3
            x = (G.standard_normal((T, K)) * 0.3).astype(np.float32)
            if abi == "q8":
                xin, q, da = quant_q8(x); xd = (q.reshape(T, K // 32, 32).astype(np.float64) * da[:, :, None]).reshape(T, K)
            else:
                xin, xd = x, x.astype(np.float64)
            y0 = (G.standard_normal((T, NR)) * 0.1).astype(np.float32) if acc else np.zeros((T, NR), np.float32)
            name = f"g_mv_fp8pt_k{K}_{abi}_r{R}"
            out = harness.run_kernel(loom_run, kf, name, (T, NR // R, 1), [("i32", NR), ("i32", T), ("i32", acc)],
                                     [xin, w, np.frombuffer(wsb, np.uint8), y0], {3: np.float32})
            y = out[3].astype(np.float64).reshape(T, NR)
            want = xd @ W.T + (y0.astype(np.float64) if acc else 0)
            e = harness.score(y, want); ok = e < 2e-6; fails += not ok
            print(f"{name} accumulate={acc} L3 q_proj rows 0-{NR - 1}: {e:.2e} {'PASS' if ok else 'FAIL'}")
    # BF16 weights (GDN in_proj_a, [48, 5120] as published; %ws bound but unread)
    pa = "model.language_model.layers.0.linear_attn.in_proj_a.weight"
    wb = np.frombuffer(tensor(pa), np.uint16).reshape(48, K)
    Wb = (wb.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    kb = os.path.join(td, "kb.loom")
    subprocess.run([sys.executable, os.path.join(H, "gen_card_fp8.py"), card, kb, "f32:5120:1:bf16", "q8:5120:1:bf16"], check=True, capture_output=True)
    for abi in ("f32", "q8"):
        T = 4; x = (G.standard_normal((T, K)) * 0.3).astype(np.float32)
        if abi == "q8":
            xin, q, da = quant_q8(x); xd = (q.reshape(T, K // 32, 32).astype(np.float64) * da[:, :, None]).reshape(T, K)
        else:
            xin, xd = x, x.astype(np.float64)
        name = f"g_mv_bf16_k{K}_{abi}_r1"
        out = harness.run_kernel(loom_run, kb, name, (T, 48, 1), [("i32", 48), ("i32", T), ("i32", 0)],
                                 [xin, wb.view(np.uint8).reshape(-1), np.zeros(4, np.uint8), np.zeros((T, 48), np.float32)], {3: np.float32})
        e = harness.score(out[3].astype(np.float64).reshape(T, 48), xd @ Wb.T); ok = e < 2e-6; fails += not ok
        print(f"{name} L0 in_proj_a (BF16 48x{K}): {e:.2e} {'PASS' if ok else 'FAIL'}")
print("test_card_fp8:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
