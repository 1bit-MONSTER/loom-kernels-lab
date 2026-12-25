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
"""cl-i679 (engine#679): the native Q6_K linear (flashnext/q6_k.loom, fn_q6_k_test_linear) on a REAL Q6_K matrix of the
Flash-Next UD-IQ3_XXS file, against the exact oracle: bf16 activations x the bit-exact Q6_K decode (q6k_repack.unpack,
proven against gguf-py), accumulated in f64.

usage: test_q6k_linear.py LOOM_RUN Q6K_BYTES N K [tokens] [seed]
  LOOM_RUN is loom-run, or inkling2/tests/loom-run-batch.sh to record/replay through one box-hold ticket."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'inkling2', 'tests'))
from q6k_repack import unpack  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402

KERNEL = os.path.join(PKG, 'q6_k.loom')
ROOT = 'fn_q6_k_test_linear'


def bf16_round(x):
    """f32 -> nearest-even bf16, returned as (uint16 bits, f64 values)."""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return u, (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def main():
    loom_run, wpath = sys.argv[1:3]
    n, k = int(sys.argv[3]), int(sys.argv[4])
    t = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 7)
    raw = open(wpath, 'rb').read()
    codes, scales = unpack(raw, k)
    assert codes.shape == (n, k), (codes.shape, n, k)
    w = codes.astype(np.float64) * np.repeat(scales.astype(np.float64), 16, axis=1)
    x = (rng.standard_normal((t, k)) * rng.uniform(0.05, 3.0, (t, 1))).astype(np.float32)
    x[0, :64] = 0.0                                          # an all-zero span
    xb, xv = bf16_round(x)
    work = os.path.join(HERE, 'work')
    os.makedirs(work, exist_ok=True)
    p = {}
    for name, a in (('x', xb.view(np.uint8).reshape(-1)), ('w', np.frombuffer(raw, np.uint8)),
                    ('y', np.zeros(t * n * 4, np.uint8))):
        p[name] = os.path.join(work, f'q6k_{n}x{k}_t{t}_{name}.npy')
        np.save(p[name], a)
    args = [loom_run, KERNEL, '--device=amdgpu', f'--root={ROOT}',
            f'--workgroup-count={n // 4},{(t + 3) // 4},1', '--output-max-element-count=100000000',
            f'--kernel-input-value=i32={t}', f'--kernel-input-value=i32={k}', f'--kernel-input-value=i32={n}']
    args += [f'--kernel-input-buffer=@{p[name]}' for name in ('x', 'w', 'y')]
    y = run_loom(args, 2).reshape(t, n)
    exact = xv @ w.T
    err = np.abs(y - exact).max() / np.abs(exact).max()
    ok = err < 1e-5 and np.isfinite(y).all()
    print(f'{ROOT} T={t} [{n}x{k}]: max|d|/max|ref| vs exact oracle {err:.2e} -> {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
