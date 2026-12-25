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
# gguf_locate.py <split.gguf> [name ...]: "<name> <type> <dims> <abs offset> <nbytes>" per tensor, from the header only.
# Standard library only (the box has no numpy). Used to cut one tensor's exact bytes out of a split with dd.
import struct
import sys

# ggml type -> (name, values per block, bytes per block)
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20), 6: ('Q5_0', 32, 22),
         7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34), 10: ('Q2_K', 256, 84), 11: ('Q3_K', 256, 110),
         12: ('Q4_K', 256, 144), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 16: ('IQ2_XXS', 256, 66),
         17: ('IQ2_XS', 256, 74), 18: ('IQ3_XXS', 256, 98), 20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110),
         22: ('IQ2_S', 256, 82), 23: ('IQ4_XS', 256, 136), 30: ('BF16', 1, 2), 42: ('Q2_0', 64, 18)}
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def main(path, wanted):
    f = open(path, 'rb')

    def u(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]

    def s():
        return f.read(u('Q')).decode('utf-8', 'replace')

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = u('I'), u('Q')
            return [val(et) for _ in range(n)]
        return u(SCALAR[t])

    if f.read(4) != b'GGUF':
        raise SystemExit(f'{path}: not a GGUF')
    u('I')
    n_tensors, n_kv = u('Q'), u('Q')
    alignment = 32
    for _ in range(n_kv):
        key = s()
        v = val(u('I'))
        if key == 'general.alignment':
            alignment = int(v)
    infos = []
    for _ in range(n_tensors):
        name = s()
        dims = [u('Q') for _ in range(u('I'))]
        ty, rel = u('I'), u('Q')
        infos.append((name, dims, ty, rel))
    data_start = (f.tell() + alignment - 1) // alignment * alignment
    for name, dims, ty, rel in infos:
        if wanted and name not in wanted:
            continue
        tname, per_block, block_bytes = TYPES.get(ty, (str(ty), 0, 0))
        count = 1
        for d in dims:
            count *= d
        nbytes = count // per_block * block_bytes if per_block else -1
        print(name, tname, 'x'.join(map(str, dims)), data_start + rel, nbytes)


if __name__ == '__main__':
    main(sys.argv[1], set(sys.argv[2:]))
