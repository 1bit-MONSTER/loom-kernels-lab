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
# (The CARD this writes contains only loom-fun's r8 programs (Apache-2.0) plus binding glue - see README.)
"""cl-nvfp4 (rc2): re-card loom-fun's Inkling-2-Mini r8 (4e018e88) for unsloth's NEW mainline GGUF layout
(Inkling-2-Mini-UD-Q4_K_XL.gguf e6427665 at unsloth/Inkling-2-Mini-GGUF@8078d149) without changing any kernel math.
The mainline file holds r8's bytes, regrouped (checked tensor by tensor, see README):
  - blk.N.loop_{attn,k,v,mlp}_{down,forget,gain} -> blk.N.loop_{q,k,v,ffn}_ctrl_{down,forget,gain}  (byte-identical)
  - global loop_res_query / loop_kv_res_query [2304,24] -> per-block blk.b.loop_msg_query [2304,4]
    = rows [res 2i, kv 2i, kv 2i+1, res 2i+1], i = b - 6
r8's g_ink_mix2_q4(_lv) reads res[r], res[r+1], kv[r], kv[r+1] (r = 2i). The *_mq twins read the same four rows from
one block's loop_msg_query (rows 0, 3, 1, 2); every launch moves to its block's tensor. Same floats -> same results.
Drafter: r8's programs read the OLD drafter, still in the repo root as dspark-Inkling-2-Mini-Q8_0_Old.gguf (2ec78510).
usage: recard_mainline.py <r8 card dir> <out dir>"""
import json, os, re, shutil, sys

SRC, OUT = sys.argv[1:3]
REV = "8078d149286eec7193795413b9e0643da6d11fa1"
MAIN = ("Inkling-2-Mini-UD-Q4_K_XL.gguf", 17629760736, "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3")
DRAFT = ("dspark-Inkling-2-Mini-Q8_0_Old.gguf", 402278560, "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773")
REN = {"attn": "q_ctrl", "k": "k_ctrl", "v": "v_ctrl", "mlp": "ffn_ctrl"}
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns(".git", "parameter", "dev"))


def rename(name):
    return re.sub(r"loop_(attn|k|v|mlp)_(down|forget|gain)", lambda m: f"loop_{REN[m.group(1)]}_{m.group(2)}", name)


# 1. weight policy: names are hex rodata (+ a comment line each)
p = os.path.join(OUT, "weights.loom"); w = open(p).read(); n_hex = 0
def hx(m):
    global n_hex
    s = bytes.fromhex(m.group(1)).decode(); t = rename(s)
    if t != s: n_hex += 1
    return f'bytes("{t.encode().hex()}")'
w = re.sub(r'bytes\("([0-9a-f]+)"\)', hx, w)
w, n_com = re.subn(r'(?m)^// "([^"]+)"$', lambda m: f'// "{rename(m.group(1))}"', w)
assert n_hex == 144, n_hex
open(p, "w").write(w)

# 2. llm.loom: renamed parameters, per-block loop queries, *_mq kernels
p = os.path.join(OUT, "program", "llm.loom"); s = open(p).read()
s, n_par = re.subn(r'(command\.parameter %weights, ")([^"]*loop_(?:attn|k|v|mlp)_(?:down|forget|gain)\.weight)"',
                   lambda m: m.group(1) + rename(m.group(2)) + '"', s)
assert n_par == 576, n_par
QV = "view<36864xi8>"   # 2304 x 4 f32
def twin(name):
    i = s.index(f'kernel.def export("{name}")'); j = s.index("\n}\n", s.index("} launch(", i)) + 3
    k = s[i:j].replace(f'export("{name}") @{name}(', f'export("{name}_mq") @{name}_mq(')
    # rows: query0 = query1 = the block tensor; res 2i -> 0, res 2i+1 -> 3, kv 2i -> 1, kv 2i+1 -> 2 (q_row_off = 0)
    k = k.replace("%qv0[%qr1,", "%qv0[%mq3,").replace("%qv1[%qr1,", "%qv1[%mq2,").replace("%qv1[%qr0,", "%qv1[%mq1,")
    assert "%qr1," not in k.split("} launch(", 1)[1].replace("%qr1 = ", ""), name
    a = k.index("  %qv0 = buffer.view %query0")
    k = k[:a] + "".join(f"  %mq{r}_c = index.constant {r} : index\n  %mq{r} = index.assume %mq{r}_c [lt(%mq{r}_c, %q_total)] : index\n"
                        for r in (1, 2, 3)) + k[a:]
    return k
tw = twin("g_ink_mix2_q4") + twin("g_ink_mix2_q4_lv")
a = s.index('kernel.def export("g_ink_mix2_q4")'); s = s[:a] + tw + s[a:]
n_launch = 0
def cmd(body):
    global n_launch
    lro = {m.group(1): int(m.group(2)) for m in re.finditer(r"%(lro_\d+) = index\.constant (\d+) : index", body)}
    defs = (f'  %mq_off0 = index.constant 0 : index\n  %mq_total = index.constant 4 : index\n' +
            "".join(f'  %lmq_{b} = command.parameter %weights, "blk.{b}.loop_msg_query.weight" : {QV}\n' for b in range(6, 18)))
    body, k = re.subn(r'  %loop_res_q = command\.parameter %weights, "loop_res_query\.weight" : view<221184xi8>\n'
                      r'  %loop_kv_q = command\.parameter %weights, "loop_kv_res_query\.weight" : view<221184xi8>\n', defs, body)
    assert k == 1, k
    def l(m):
        global n_launch
        kn, args, types = m.group(1), m.group(2).split(", "), m.group(3)
        r = lro[args[2][1:]]; assert r % 2 == 0 and 0 <= r <= 22, r
        b = 6 + r // 2
        assert args[3] == "%cQLOOP" and args[7] == "%loop_res_q" and args[8] == "%loop_kv_q", args
        args[2], args[3], args[7], args[8] = "%mq_off0", "%mq_total", f"%lmq_{b}", f"%lmq_{b}"
        n_launch += 1
        return f"kernel.launch @{kn}_mq[%t]({', '.join(args)}) : {types.replace('view<221184xi8>', QV)}"
    body = re.sub(r"kernel\.launch @(g_ink_mix2_q4(?:_lv)?)\[%t\]\(([^)]*)\) : (\[index\]\([^)]*\))", l, body)
    assert "%loop_res_q" not in body and "%loop_kv_q" not in body
    return body
for name in ("llm_advance", "llm_verify"):
    i = s.index(f"command.def public target(@device) @{name}()"); j = s.index("\ncommand.def ", i + 10)
    s = s[:i] + cmd(s[i:j]) + s[j:]
assert n_launch == 72, n_launch
assert "loop_res_query" not in s and "loop_kv_res_query" not in s
open(p, "w").write(s)

# 3. model.json + lock: unsloth @8078d149, mainline root file + the _Old drafter (kept under the card's parameter path)
mp = os.path.join(OUT, "model.json"); m = json.load(open(mp))
m["model"]["name"] = "Inkling-2-Mini (Loom port of loom-fun r8, re-carded for unsloth's mainline GGUF layout)"
fs = m["variants"]["gguf"]["services"]["chat"]["parameters"]
fs["model"]["files"][0]["origin"] = f"@checkpoint/{MAIN[0]}"
fs["draft"]["files"][0]["origin"] = f"@checkpoint/{DRAFT[0]}"
m["origins"]["checkpoint"]["revision"] = REV
json.dump(m, open(mp, "w"), indent=1)
lp = os.path.join(OUT, "model.json.lock"); lk = json.load(open(lp))
lk["origins"]["checkpoint"]["requested"]["revision"] = lk["origins"]["checkpoint"]["resolved"]["revision"] = REV
lk["files"] = [f for f in lk["files"] if not f["origin"].startswith("@checkpoint/")] + [
    {"origin": f"@checkpoint/{MAIN[0]}", "size": MAIN[1], "sha256": MAIN[2]},
    {"origin": f"@checkpoint/{DRAFT[0]}", "size": DRAFT[1], "sha256": DRAFT[2]}]
json.dump(lk, open(lp, "w"), indent=2)
print("ok", {"policy_names": n_hex, "comments": n_com, "params": n_par, "mq_launches": n_launch})
