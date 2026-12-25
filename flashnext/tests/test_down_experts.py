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
"""cl-i679 (engine#679): routed down rows in IQ4_NL / Q2_0 (flashnext/experts_down.loom, fn_down_test_expert) on REAL
experts of the Flash-Next UD-IQ3_XXS file, in the card's down launch shape, against the exact oracle: bf16 SwiGLU-shaped
inputs x gguf-py's dequantize of the same bytes, accumulated in f64.

usage: test_down_experts.py LOOM_RUN iq4nl|q2_0|iq4xs WEIGHT_BYTES [experts] [tokens] [slots] [seed]
  WEIGHT_BYTES: the first <experts> experts of an [experts, rows, width] tensor (down: 2560 x 640; IQ4_XS gate/up: 640 x 2560), cut with dd (gguf_locate.py)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'inkling2', 'tests'))
sys.path.insert(0, os.environ.get('GGUF_PY', 'gguf-py'))
from gguf import GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402
from test_q6k_linear import bf16_round  # noqa: E402

KERNEL = os.path.join(PKG, 'experts_down.loom')
ROOT = 'fn_down_test_expert'
# name -> (ggml type, values per block, block bytes, kernel format code, width, rows)
FORMATS = {'iq4nl': (GGMLQuantizationType.IQ4_NL, 32, 18, 0, 640, 2560),
           'q2_0': (GGMLQuantizationType.Q2_0, 64, 18, 1, 640, 2560),
           'iq4xs': (GGMLQuantizationType.IQ4_XS, 256, 136, 2, 2560, 640)}


def main():
    loom_run, fmt, wpath = sys.argv[1:4]
    experts = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    slots = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    rng = np.random.default_rng(int(sys.argv[7]) if len(sys.argv) > 7 else 13)
    qtype, per_block, block_bytes, code, WIDTH, ROWS = FORMATS[fmt]
    row_bytes = WIDTH // per_block * block_bytes
    raw = open(wpath, 'rb').read()
    assert len(raw) == experts * ROWS * row_bytes, (len(raw), experts * ROWS * row_bytes)
    w = dequantize(np.frombuffer(raw, np.uint8).reshape(experts * ROWS, row_bytes), qtype).astype(np.float64)
    ids = np.stack([rng.choice(experts, slots, replace=False) for _ in range(tokens)]).astype(np.int32)
    # SwiGLU outputs are small with a heavy tail; scale per (token, slot)
    x = (rng.standard_normal((tokens, slots, WIDTH)) * rng.uniform(0.01, 2.0, (tokens, slots, 1))).astype(np.float32)
    xb, xv = bf16_round(x)
    os.makedirs(os.path.join(HERE, 'work'), exist_ok=True)
    arrays = (('x', xb.view(np.uint8).reshape(-1)), ('ids', ids.view(np.uint8).reshape(-1)),
              ('w', np.frombuffer(raw, np.uint8)), ('y', np.zeros(tokens * slots * ROWS * 4, np.uint8)))
    p = {}
    for name, a in arrays:
        p[name] = os.path.join(HERE, 'work', f'down_{fmt}_{os.path.basename(wpath)}_t{tokens}_{name}.npy')
        np.save(p[name], a)
    args = [loom_run, KERNEL, '--device=amdgpu', f'--root={ROOT}',
            f'--workgroup-count={ROWS // 4},{tokens},{slots}', '--output-max-element-count=100000000']
    args += [f'--kernel-input-value=i32={v}' for v in (code, WIDTH, ROWS, slots, tokens)]
    args += [f'--kernel-input-buffer=@{p[n]}' for n, _ in arrays]
    y = run_loom(args, 3).reshape(tokens, slots, ROWS)
    exact = np.stack([np.stack([xv[t, s] @ w[ids[t, s] * ROWS:(ids[t, s] + 1) * ROWS].T for s in range(slots)])
                      for t in range(tokens)])
    err = np.abs(y - exact).max() / np.abs(exact).max()
    shifted = np.stack([np.stack([xv[t, s] @ w[((ids[t, s] + 1) % experts) * ROWS:((ids[t, s] + 1) % experts + 1) * ROWS].T
                                  for s in range(slots)]) for t in range(tokens)])
    control = np.abs(y - shifted).max() / np.abs(shifted).max()
    ok = err < 1e-5 and np.isfinite(y).all()
    print(f'{ROOT} {fmt}: experts {experts}, {tokens} tokens x {slots} slots, max|d|/max|ref| {err:.2e} '
          f'(wrong-routing control {control:.2e}) -> {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
