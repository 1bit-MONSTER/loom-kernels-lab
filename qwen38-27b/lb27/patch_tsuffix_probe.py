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
"""cl-loomfun: chat.tools_suffix_on (the tools block's closing text when thinking is on, when it differs: Dirk-Qwen3.8
adds a think example and two reminder lines) in kit-family's chat_probe.py. Idempotent. usage: FILE"""
import sys
p = sys.argv[1]; s = open(p).read()
if "tools_suffix_on" in s:
    print("already patched"); sys.exit(0)
def sub(old, new):
    global s
    assert s.count(old) == 1, (old[:80], s.count(old))
    s = s.replace(old, new)
sub('''        chat["tools_suffix"] = tools_suffix
''', '''        chat["tools_suffix"] = tools_suffix
        if "enable_thinking" in kw0:   # the closing text may differ with thinking on (tools_suffix_on, Dirk-Qwen3.8)
            t_on = T.render([{"role": "user", "content": "USERPROBE1"}], tools=TOOLS, enable_thinking=True)
            b_on = t_on[:t_on.index("USERPROBE1")]
            b_on = b_on[len(bos):] if bos and b_on.startswith(bos) else b_on
            b_on = b_on[:len(b_on) - len(chat["user_prefix"]) - len(sys_suffix(chat))]
            if printed[1] in b_on:
                on_suffix = b_on[b_on.rindex(printed[1]) + len(printed[1]):]
                if on_suffix != tools_suffix:
                    chat["tools_suffix_on"] = on_suffix
                    notes.append(f"the tools block closes differently with thinking on (tools_suffix_on, {len(on_suffix)} B)")
''')
sub('''        tb = chat["tools_prefix"] + printed + chat["tools_suffix"]
''', '''        tb = chat["tools_prefix"] + printed + (chat["tools_suffix_on"] if on and "tools_suffix_on" in chat else chat["tools_suffix"])
''')
open(p, "w").write(s); print("patched")
