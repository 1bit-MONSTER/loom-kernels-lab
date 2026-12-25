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
"""cl-nvfp4 native-format program, M0: exact CPU reference decoders (numpy) for the weight formats our Loom kernels
read AS PUBLISHED. Every kernel test compares against these. Facts checked on real tensors (native/tests/check_layouts.py):

NVFP4, published safetensors (Thinking Machines Inkling-2-Mini experts; modelopt / compressed-tensors use the same codes):
  codes  u8  [..., N, K/2]  two E2M1 per byte, LOW nibble = even k, high = odd k (consecutive pairs)
  scale  E4M3 [..., N, K/16] one per 16 consecutive k (bytes; decode as E4M3, all positive in practice)
  global f32: Inkling = per-expert amax[E] / outer_scale_denominator (2688 = 6*448); modelopt = weight_scale_2 (scalar)
  value = E2M1(code) * E4M3(scale) * global
NVFP4, ggml / GGUF type 40 (unsloth's GGUF of the same weights): per 64 values 4 scale bytes (the SAME E4M3 bytes) +
  32 code bytes with nibbles REORDERED (low = j, high = j+8 within each 16); ggml decodes kvalues x2 and the scale x0.5
  and stores the global in a `.scale` f32 tensor = amax/denominator. Same values, different code bytes -> not a
  byte-preserving container for published weights (our kernels read the published layout).
MXFP8 (Inkling L20-23, OCP MX): E4M3 (or E5M2) [..., N, K] + E8M0 u8 [..., N, K/32]; value = fp8 * 2^(e - 127).
FP8 per-tensor / per-channel (modelopt / compressed-tensors): E4M3 [N, K] * scale (scalar or [N])."""
import numpy as np

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def e4m3(b):
    """OCP E4M3FN: bias 7, no inf, 0x7F/0xFF = NaN."""
    b = np.asarray(b, np.uint8).astype(np.int64)
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return np.where(s == 1, -v, v)


def e5m2(b):
    b = np.asarray(b, np.uint8).astype(np.int64)
    s, e, m = (b >> 7) & 1, (b >> 2) & 31, b & 3
    v = np.where(e == 0, m / 4.0 * 2.0 ** -14, (1 + m / 4.0) * 2.0 ** (e - 15))
    v = np.where(e == 31, np.where(m == 0, np.inf, np.nan), v)
    return np.where(s == 1, -v, v)


def e8m0(b):
    b = np.asarray(b, np.uint8).astype(np.int64)
    return np.where(b == 255, np.nan, 2.0 ** (b - 127))


def nvfp4_published(codes, scale, glob):
    """codes u8 [..., N, K/2], scale u8 (E4M3 bytes) [..., N, K/16], glob scalar or [...] (per leading index) -> f64 [..., N, K]."""
    codes = np.asarray(codes, np.uint8)
    lo, hi = codes & 15, codes >> 4
    v = E2M1[np.stack([lo, hi], axis=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)]
    s = np.repeat(e4m3(scale), 16, axis=-1)
    g = np.asarray(glob, np.float64).reshape(np.shape(glob) + (1,) * (codes.ndim - np.ndim(glob)))
    return v * s * g


def nvfp4_ggml_blocks(raw, rows, k):
    """ggml block_nvfp4 rows (bytes) -> f64 [rows, k] WITHOUT the `.scale` global (multiply it in)."""
    q = np.frombuffer(bytes(raw), np.uint8).reshape(rows, k // 64, 36)
    sc, cb = q[:, :, :4], q[:, :, 4:].reshape(rows, k // 64, 4, 8)
    codes = np.concatenate([cb & 15, cb >> 4], axis=3)             # [rows, nb, 4, 16]: low = j, high = j + 8
    return (E2M1[codes] * e4m3(sc)[..., None]).reshape(rows, k)


def mxfp8(w, s, fmt="e4m3"):
    """w u8 [..., N, K] fp8 bytes, s u8 [..., N, K/32] E8M0 -> f64."""
    f = e4m3 if fmt == "e4m3" else e5m2
    return f(w) * np.repeat(e8m0(s), 32, axis=-1)


def fp8_scaled(w, scale, fmt="e4m3"):
    """w u8 [N, K], scale scalar or [N] (per output channel) -> f64."""
    f = e4m3 if fmt == "e4m3" else e5m2
    sc = np.asarray(scale, np.float64)
    return f(w) * (sc[:, None] if sc.ndim == 1 else sc)


def published_to_ggml_codes(codes32):
    """32 published code bytes (one 64-value block) -> the ggml nibble order (for cross-checks only)."""
    v = []
    for b in codes32:
        v += [b & 15, b >> 4]
    return bytes(v[16 * g + i] | (v[16 * g + i + 8] << 4) for g in range(4) for i in range(8))
