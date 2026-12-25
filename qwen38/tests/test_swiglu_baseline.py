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
"""cl-nvfp4 M4(b): precision BASELINE of the card's OWN f16-staged SwiGLU GEMM (g_gemm_q4_0_swiglu{,_m128}, unmodified,
loom-fun MIT) on synthetic Q4_0 weights, same activations / inverse / oracle method as test_swiglu_twin.py. If the card's
own rdna3 path lands at the same ~1e-5, that is the path's precision (not our NVFP4 twin) and the twin's bar follows it.
Q4_0 block: f16 d + 16 bytes; value = (nibble - 8) * d, low nibble = j, high = j + 16 (ggml).
usage: test_swiglu_baseline.py <loom-run> <card llm.loom> <kernel>..."""
import os, re, sys
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(H), "native"))
import harness  # noqa: E402

loom_run, card, names = sys.argv[1], sys.argv[2], sys.argv[3:]; G = np.random.default_rng(121); fails = 0
K, NR = 5120, 512


def q4_0(rows):
    d = (G.uniform(0.002, 0.02, (rows, K // 32))).astype(np.float16)
    q = G.integers(0, 16, (rows, K // 32, 32)).astype(np.uint8)
    blocks = np.concatenate([d.view(np.uint8).reshape(rows, K // 32, 2), (q[:, :, :16] | (q[:, :, 16:] << 4))], axis=2)
    W = ((q.astype(np.float64) - 8) * d.astype(np.float64)[:, :, None]).reshape(rows, K)
    return blocks.reshape(rows, -1), W


src = open(card).read()
kf = "/tmp/claude-q4sw.loom" if os.path.isdir("/tmp") else "q4sw.loom"
body = "target.decl @device\namdgpu.target<gfx11-generic> @rdna3\namdgpu.target<gfx12-generic> @rdna4\n"
for helper in ("g_q4_0_values",):
    body += re.search(r"(?ms)^func\.def inline @" + helper + r"\(.*?^\}\n", src).group(0)
for nm in names:
    body += re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("' + nm + r'"\).*?(?=^(?:kernel|func|command|template)\.def )', src).group(0)
open(kf, "w").write(body)
silu = lambda z: z / (1 + np.exp(-z))
bg, Wg = q4_0(NR); bu, Wu = q4_0(NR)
for nm in names:
    kt = re.search(r'(?ms)export\("' + nm + r'"\).*?\} launch', body).group(0)
    cs = dict(re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
    rt = int(cs[re.search(r"%row_tiles = index\.div %rows, %(\w+)", kt).group(1)]); ot = int(cs[re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])
    R = 2 * rt
    x = (G.standard_normal((R, K)) * 0.3).astype(np.float16); inv = G.uniform(0.5, 2.0, R).astype(np.float32)
    sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
    out = harness.run_kernel(loom_run, kf, nm, (NR // ot, R // rt, 1), [("i32", R), ("i32", K), ("i32", NR)],
                             [x, sc, bg, bu, np.zeros(R * NR, np.float32)], {4: np.float32})
    y = out[4].astype(np.float64).reshape(R, NR); xd = x.astype(np.float64)
    want = silu((xd @ Wg.T) * inv[:, None]) * (xd @ Wu.T) * inv[:, None]
    print(f"BASELINE card's own {nm} tiles {rt}x{ot} rows={R}: max|d|/max|ref| {harness.score(y, want):.2e}")
