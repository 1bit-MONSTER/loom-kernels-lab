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
# Copyright 2026 1bit-MONSTER. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""cl-loomfun LB27-LOOM: a header-only SPARSE copy of a Hugging Face GGUF at a pinned revision, for building Loom cards
without downloading the weights. Fetches the GGUF header (metadata + tensor infos, up to the data section's start) by HTTP
range, writes it, then truncates the file to the true size (sparse: the tensor data reads as zeros and takes no disk).
Never use the result for inference; a card built from it binds the REAL file by sha256 in model.json.lock.
usage: sparse_gguf.py REPO REVISION FILE OUT   (HF_TOKEN from env if set; never printed)"""
import json, os, struct, sys, urllib.request
repo, rev, name, out = sys.argv[1:5]
url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
hdr = {"User-Agent": "loom-card-prep"}
if os.environ.get("HF_TOKEN"): hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
def get(a, b):
    r = urllib.request.urlopen(urllib.request.Request(url, headers={**hdr, "Range": f"bytes={a}-{b}"}), timeout=120)
    return r.read(), r.headers.get("Content-Range")
meta = json.load(urllib.request.urlopen(urllib.request.Request(
    f"https://huggingface.co/api/models/{repo}/tree/{rev}" + ("/" + os.path.dirname(name) if "/" in name else ""), headers=hdr), timeout=60))
ent = [e for e in meta if e["path"] == name]
if not ent: sys.exit(f"{name} not in {repo}@{rev}")
size = ent[0]["size"]; sha = (ent[0].get("lfs") or {}).get("oid")
# parse incrementally: grow the buffer until the tensor-info table is complete
buf = b""; want = 1 << 24
while True:
    chunk, _ = get(len(buf), min(size, want) - 1); buf += chunk
    try:
        p = 4
        def rd(fmt):
            global p; v = struct.unpack_from(fmt, buf, p); p += struct.calcsize(fmt); return v[0]
        def rs():
            global p; n = rd("<Q"); s = buf[p:p + n]; p += n
            if p > len(buf): raise IndexError
            return s
        assert buf[:4] == b"GGUF"; ver = rd("<I"); nt = rd("<Q"); nkv = rd("<Q"); align = 32
        SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def val(t):
            global p
            if t == 8: return rs()
            if t == 9:
                at = rd("<I"); n = rd("<Q")
                if at == 8:
                    for _ in range(n): rs()
                else: p += SZ[at] * n
                if p > len(buf): raise IndexError
                return None
            v = buf[p:p + SZ[t]]; p += SZ[t]
            if p > len(buf): raise IndexError
            return v
        for _ in range(nkv):
            k = rs(); t = rd("<I"); v = val(t)
            if k == b"general.alignment": align = struct.unpack("<I", v)[0]
        for _ in range(nt):
            rs(); nd = rd("<I"); p += 8 * nd + 4 + 8
            if p > len(buf): raise IndexError
        data0 = (p + align - 1) // align * align
        break
    except (IndexError, struct.error):
        if want >= size or want >= (1 << 28): sys.exit('header not parsed within %d bytes' % want)
        want *= 2
with open(out, "wb") as f:
    f.write(buf[:data0]); f.truncate(size)
json.dump({"repo": repo, "revision": rev, "file": name, "size": size, "sha256": sha, "header_bytes": data0},
          open(out + ".sparse.json", "w"))
print(f"{name}: header {data0} B of {size} B (sparse), sha256 {sha}")
