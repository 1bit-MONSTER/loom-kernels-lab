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
"""cl-nvfp4 M0: re-derive the layout facts in native/ref.py from REAL bytes (HTTP range reads; ~100 KB, no download):
Inkling-2-Mini published NVFP4 expert rows (thinkingmachines@b85c3cfa) vs unsloth's ggml GGUF of the same weights
(Old_Support root layout @8078d149): same scale bytes, codes = published pairs reordered, global = amax/denominator,
and nvfp4_published == nvfp4_ggml_blocks * .scale for whole rows (bit-identical in f64). Network needed; exit 0 = pass."""
import json, os, struct, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ref  # noqa: E402

PUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors"
GG = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file"
# GGUF tensor-data offsets (header of the file above; data section start + tensor offset), blk.0 down_exps
GG_DOWN, GG_DOWN_SCALE = None, None


def rng(u, a, n):
    return subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", u], capture_output=True, check=True).stdout


def gguf_offsets():
    hdr = rng(GG, 0, 33554432); o = [0]
    def r(f):
        v = struct.unpack_from(f, hdr, o[0]); o[0] += struct.calcsize(f); return v[0]
    def s():
        n = r("<Q"); v = hdr[o[0]:o[0] + n]; o[0] += n; return v.decode()
    def skip(t):
        if t == 8: s(); return
        if t == 9:
            at = r("<I"); n = r("<Q"); [skip(at) for _ in range(n)]; return
        o[0] += struct.calcsize({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t])
    o[0] = 8; nt = r("<Q"); nkv = r("<Q"); align = 32
    for _ in range(nkv):
        k = s(); t = r("<I")
        if k == "general.alignment": align = r("<I")
        else: skip(t)
    ten = {}
    for _ in range(nt):
        n = s(); nd = r("<I"); [r("<Q") for _ in range(nd)]; r("<I"); ten[n] = r("<Q")
    base = (o[0] + align - 1) // align * align
    return base + ten["blk.0.ffn_down_exps.weight"], base + ten["blk.0.ffn_down_exps.scale"]


def main():
    n = struct.unpack("<Q", rng(PUB, 0, 8))[0]; H = json.loads(rng(PUB, 8, n)); base = 8 + n
    off = lambda name: base + H[f"model.llm.layers.0.mlp.experts.{name}"]["data_offsets"][0]
    K, ROWS = 1152, 4                                   # w2: [128, 2304, 1152]; check rows 0-3 of expert 0
    codes = np.frombuffer(rng(PUB, off("w2_weight"), ROWS * K // 2), np.uint8).reshape(ROWS, K // 2)
    scale = np.frombuffer(rng(PUB, off("w2_weight_scale"), ROWS * K // 16), np.uint8).reshape(ROWS, K // 16)
    amax = struct.unpack("<f", rng(PUB, off("w2_weight_amax"), 4))[0]
    den = struct.unpack("<f", rng(PUB, off("w2_weight_outer_scale_denominator"), 4))[0]
    gw, gs = gguf_offsets()
    blocks = rng(GG, gw, ROWS * K // 64 * 36); gscale = struct.unpack("<f", rng(GG, gs, 4))[0]
    b = np.frombuffer(blocks, np.uint8).reshape(ROWS, K // 64, 36)
    ok = True
    ok &= bool((b[:, :, :4].reshape(ROWS, -1) == scale).all()); print("scale bytes identical:", ok)
    reo = all(ref.published_to_ggml_codes(codes[r, 32 * j:32 * j + 32]) == bytes(b[r, j, 4:]) for r in range(ROWS) for j in range(K // 64))
    print("codes = published pairs reordered (j, j+8):", reo); ok &= reo
    g_ok = abs(gscale / (amax / den) - 1) < 1e-6; print(f"global .scale {gscale:.9g} == amax/den {amax / den:.9g}:", g_ok); ok &= g_ok
    a = ref.nvfp4_published(codes, scale, np.float32(amax / den)); c = ref.nvfp4_ggml_blocks(blocks, ROWS, K) * np.float32(gscale)
    eq = bool(np.array_equal(a, c)); print("decoded rows identical (published vs ggml):", eq); ok &= eq
    print("check_layouts:", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


main()
