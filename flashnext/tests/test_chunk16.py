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
"""cl-i679 (engine#679): the prefill decoders (fn_iq4nl_chunk16 / fn_q2_0_chunk16 / fn_iq4xs_chunk16, the card's expert
GEMM contract) dequantize REAL rows exactly: every value scale * code + bias vs gguf-py's dequantize, bit for bit.

usage: test_chunk16.py LOOM_RUN iq4nl|q2_0|iq4xs WEIGHT_BYTES [rows]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'inkling2', 'tests'))
sys.path.insert(0, os.environ.get('GGUF_PY', 'gguf-py'))
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402

# name -> (ggml type, kernel format code, row width, row bytes)
FORMATS = {'iq4nl': (T.IQ4_NL, 0, 640, 20 * 18), 'q2_0': (T.Q2_0, 1, 640, 10 * 18), 'iq4xs': (T.IQ4_XS, 2, 2560, 10 * 136),
           # grid formats: fn_iq_chunk16 (experts_iq.loom); code = is_iq2s
           'iq2s': (T.IQ2_S, 1, 2560, 10 * 82), 'iq3xxs': (T.IQ3_XXS, 0, 2560, 10 * 98)}
GRID = ('iq2s', 'iq3xxs')


def main():
    loom_run, fmt, wpath = sys.argv[1:4]
    rows = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    qtype, code, width, row_bytes = FORMATS[fmt]
    raw = open(wpath, 'rb').read(rows * row_bytes)
    ref = dequantize(np.frombuffer(raw, np.uint8).reshape(rows, row_bytes), qtype).astype(np.float32)
    os.makedirs(os.path.join(HERE, 'work'), exist_ok=True)
    p = {}
    for name, a in (('w', np.frombuffer(raw, np.uint8)), ('y', np.zeros(rows * width * 4, np.uint8))):
        p[name] = os.path.join(HERE, 'work', f'c16_{fmt}_{name}.npy')
        np.save(p[name], a)
    halves = rows * width // 16
    if fmt in GRID:
        from test_iq_experts import kernel_file
        args = [loom_run, kernel_file(), '--device=amdgpu', '--root=fn_iq_chunk16_test_dequant',
                f'--workgroup-count={(halves + 127) // 128},1,1', '--output-max-element-count=100000000']
        args += [f'--kernel-input-value=i32={v}' for v in (code, rows)]
    else:
        args = [loom_run, os.path.join(PKG, 'experts_down.loom'), '--device=amdgpu', '--root=fn_chunk16_test_dequant',
                f'--workgroup-count={(halves + 63) // 64},1,1', '--output-max-element-count=100000000']
        args += [f'--kernel-input-value=i32={v}' for v in (code, width, rows)]
    args += [f'--kernel-input-buffer=@{p[n]}' for n in ('w', 'y')]
    y = run_loom(args, 1).astype(np.float32).reshape(rows, width)
    # bit-equal, except that a zero may carry either sign (0 * negative d is -0.0 in gguf-py, +0.0 here): same value
    diff = np.count_nonzero((y.view(np.uint32) != ref.view(np.uint32)) & ~((y == 0) & (ref == 0)))
    rel = float(np.max(np.abs(y.astype(np.float64) - ref) / np.maximum(np.abs(ref.astype(np.float64)), 1e-30)))
    # the grid formats' scale d * (0.5 + s) * k may round in a different order than gguf-py's: allow 2 ulp there
    ok = diff == 0 or (fmt in GRID and rel <= 2.4e-7)
    print(f'fn_{fmt}_chunk16: {rows} x {width} real values, {diff} differ bit-wise from gguf-py (max rel {rel:.1e}) '
          f'-> {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
