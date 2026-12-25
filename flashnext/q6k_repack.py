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
# Q6_K -> int8 codes + one f32 scale per 16 values: the dense repack for Flash-Next UD-IQ3_XXS (engine#679, Loom route).
#
# A Q6_K value is d(f16) * sc_j(int8) * (q - 32), q in 0..63. So (q - 32) is an int8 code in -32..31 and d * sc_j is
# exact in f32 (11-bit significand x |sc| <= 128), and the full product stays within 24 bits: the repack is lossless.
# This file is the repack and its proof against gguf-py's reference dequantizer on real checkpoint bytes.
#
#   q6k_repack.py <raw Q6_K bytes> <K>   (rows = size / (K / 256 * 210); checks every value bit-for-bit)
import sys

import numpy as np
import os

QK = 256
BLOCK = 210  # ql[128] qh[64] scales[16] (int8) d (f16)


def unpack(raw, k):
    """raw Q6_K rows -> (codes int8 [rows, k] in -32..31, scales f32 [rows, k // 16])."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK)
    ql, qh = b[:, :128].astype(np.int32), b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = np.empty((b.shape[0], QK), np.int32)
    for half in range(2):                       # ggml's dequantize_row_q6_K order: two 128-value halves
        l0, h0, o = 64 * half, 32 * half, 128 * half
        for l in range(32):
            hb = qh[:, h0 + l]
            q[:, o + l + 0] = (ql[:, l0 + l] & 0xF) | (((hb >> 0) & 3) << 4)
            q[:, o + l + 32] = (ql[:, l0 + l + 32] & 0xF) | (((hb >> 2) & 3) << 4)
            q[:, o + l + 64] = (ql[:, l0 + l] >> 4) | (((hb >> 4) & 3) << 4)
            q[:, o + l + 96] = (ql[:, l0 + l + 32] >> 4) | (((hb >> 6) & 3) << 4)
    codes = (q - 32).astype(np.int8).reshape(-1, k)
    scales = (d[:, None] * sc).reshape(-1, k // 16)            # one per 16 values, exact in f32
    return codes, scales


def main(path, k):
    sys.path.insert(0, os.environ.get('GGUF_PY', 'gguf-py'))
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize
    raw = open(path, 'rb').read()
    rows = len(raw) // (k // QK * BLOCK)
    assert rows * (k // QK * BLOCK) == len(raw), 'size is not whole Q6_K rows'
    codes, scales = unpack(raw, k)
    mine = codes.astype(np.float32) * np.repeat(scales, 16, axis=1)
    ref = dequantize(np.frombuffer(raw, np.uint8).reshape(rows, -1), GGMLQuantizationType.Q6_K).astype(np.float32)
    assert ref.shape == mine.shape, (ref.shape, mine.shape)
    diff = np.count_nonzero(mine.view(np.uint32) != ref.view(np.uint32))
    print(f'{rows} x {k}: codes in [{codes.min()}, {codes.max()}], {diff} of {mine.size} values differ bit-wise')
    assert codes.min() >= -32 and codes.max() <= 31
    if diff:
        raise SystemExit('Q6_K repack is NOT exact')
    print('Q6_K repack exact')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
