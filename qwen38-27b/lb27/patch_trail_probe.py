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
"""cl-loomfun: adds chat.system_trail to kit-family's chat_probe.py (derive + simulate). Idempotent. usage: patch_trail_probe.py FILE"""
import sys
p = sys.argv[1]; s = open(p).read()
if "def system_trail(" in s:
    print("already patched"); sys.exit(0)
def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:80], s.count(old))
    s = s.replace(old, new)

# 1. the detector, before derive()
sub("def derive(template_text, bos=\"\", eos=\"\"):\n", '''class TrailStripped(Template):
    """A template whose every first system block ends with a fixed text (chat.system_trail), rendered WITHOUT it: the
    rest of derive() then reads the template's other fields as for any template; verify() checks the trail itself
    against the real template through simulate()."""
    def __init__(self, inner, chat):
        self.inner, self.chat = inner, chat
        self.bos, self.eos = inner.bos, inner.eos

    def render(self, messages, tools=None, gen=False, **kw):
        out = self.inner.render(messages, tools=tools, gen=gen, **kw)
        c = self.chat
        for x in c["system_trail"].values():
            out = out.replace(c["system_trail_separator"] + x, "", 1)
            out = out.replace(c["system_prefix"] + x + c["suffix"], "", 1)
        return out


def system_trail(T, chat, r, single, gap, bos, kw0, notes):
    """Templates that END the first system block with a fixed text, after the system message (Dirk-Qwen3.8: system
    message + '\\n\\n' + a 'terse' instruction block whose first line depends on thinking; no system message: the block
    alone). Sets chat.system_trail {"on", "off"} and chat.system_trail_separator; returns True when found."""
    head = single[:single.index("USERPROBE1")]
    head = head[len(bos):] if bos and head.startswith(bos) else head
    sp, suf = chat["system_prefix"], chat["suffix"]
    if not head.startswith(sp):
        return False
    blk = head[len(sp):]
    i = blk.find(suf)
    if i <= 0:
        return False
    off, up = blk[:i], blk[i + len(suf):]
    tail = off + suf + up
    if not up or not gap.endswith(tail) or len(gap) == len(tail):
        return False
    sep = gap[:len(gap) - len(tail)]
    on = off
    if "enable_thinking" in kw0:
        r_on = T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"}],
                        enable_thinking=True)
        r_on = r_on[len(bos):] if bos and r_on.startswith(bos) else r_on
        if "SYSPROBE" + sep not in r_on:
            return False
        on = between(r_on, "SYSPROBE" + sep, suf + up)
        if "SYSPROBE" in on or "USERPROBE1" in on:
            return False
    chat["system_trail"], chat["system_trail_separator"] = {"on": on, "off": off}, sep
    notes.append(f"every first system block ENDS with a fixed text after {sep!r} (system_trail): off {off[:50]!r}..., "
                 f"on {on[:50]!r}...")
    return True


def derive(template_text, bos="", eos=""):
''')

# 2. call it once the plain probes exist, then derive the rest from the trail-stripped template
sub('''    gap = between(r, "SYSPROBE", "USERPROBE1")
    if not gap.startswith(chat["suffix"]):
''', '''    gap = between(r, "SYSPROBE", "USERPROBE1")
    if not gap.startswith(chat["suffix"]) and system_trail(T, chat, r, single, gap, bos, kw0, notes):
        T = TrailStripped(T, chat)
        efforts = reasoning_heads(T)
        r = T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"},
                      {"role": "assistant", "content": "ASSTPROBE1"}, {"role": "user", "content": "USERPROBE2"}], **kw0)
        r = r[len(bos):] if bos and r.startswith(bos) else r
        single = T.render([{"role": "user", "content": "USERPROBE1"}], **kw0)
        gap = between(r, "SYSPROBE", "USERPROBE1")
    if not gap.startswith(chat["suffix"]):
''')

# 3. simulate(): the trail closes the first system block, which then always exists and takes the first system message
sub('''    if preamble:
        lead = chat["system_preamble_tools"] if tools else chat["system_preamble"]''', '''    trail = chat.get("system_trail")
    if trail:   # (Dirk) instructions, tools block, system message as usual, then separator + the trail; always printed
        if tools:
            sep = chat["tools_system_separator"] if body else ""
            content = instructed(body + sep + tb if chat["tools_after_system"] else tb + sep + body)
        else:
            content = instructed(body)
        tr = trail["on" if on else "off"]
        out += chat["system_prefix"] + (content + chat["system_trail_separator"] + tr if content else tr) + sys_suffix(chat)
    elif preamble:
        lead = chat["system_preamble_tools"] if tools else chat["system_preamble"]''')
sub('''        if role == "system" and i == 0 and (tools or instr or preamble or system_lead or folded) and first_system:''',
    '''        if role == "system" and i == 0 and (tools or instr or preamble or system_lead or folded or trail) and first_system:''')
open(p, "w").write(s)
print("patched")
