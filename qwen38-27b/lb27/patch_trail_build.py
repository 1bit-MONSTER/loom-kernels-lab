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
"""cl-loomfun: control.loom support for chat.system_trail and chat.tools_suffix_on in kit-family's build.py (the
chat_probe fields added by patch_trail_probe.py / patch_tsuffix_probe.py). Idempotent. usage: build.py"""
import sys
p = sys.argv[1]; s = open(p).read()
if "def patch_system_trail(" in s:
    print("already patched"); sys.exit(0)
def sub(old, new):
    global s
    assert s.count(old) == 1, (old[:80], s.count(old))
    s = s.replace(old, new)

FUNCS = r'''
def patch_system_trail(text):
    """control.loom for a template whose first system block always ENDS with a fixed text (chat_probe.system_trail,
    Dirk-Qwen3.8): chat_begin renders system_prefix + [reasoning instructions + sep] + [tools block + sep] + [system
    message] + (system_trail_separator when anything precedes) + system_trail[on|off by %thinking] + suffix for every
    request, and the first system message always merges into it. Needs the reasoning-instructions patch first (the
    templates seen so far have it). Other packages' control.loom is unchanged."""
    assert "%instructed = func.call @with_instructions(%instructions, %merged)" in text, "system_trail: needs patch_reasoning_instructions"
    trail = chat["system_trail"]
    text = sub(text, 'global.rodata.def @default_system = bytes("@@HEX_DEFAULT_SYSTEM@@")\n',
               'global.rodata.def @default_system = bytes("@@HEX_DEFAULT_SYSTEM@@")\n\n'
               f'global.rodata.def @system_trail_on = bytes("{hx(trail["on"])}")\n\n'
               f'global.rodata.def @system_trail_off = bytes("{hx(trail["off"])}")\n\n'
               f'global.rodata.def @system_trail_separator = bytes("{hx(chat["system_trail_separator"])}")\n')
    text = sub(text, "  %rendered = scf.if %has_tools -> (buffer) {\n",
               "  %trail_on = global.load @system_trail_on : buffer\n"
               "  %trail_off = global.load @system_trail_off : buffer\n"
               "  %trail = scf.select %thinking, %trail_on, %trail_off : buffer\n"
               "  %trail_separator = global.load @system_trail_separator : buffer\n"
               "  %rendered = scf.if %has_tools -> (buffer) {\n")
    # tools branch: instructions + tools block + system message (as before), then the trail
    text = sub(text, "    %block = func.call @join4(%system_prefix, %instructed, %suffix, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)\n",
               "    %tt_length = buffer.length %instructed\n"
               "    %tt_has = index.cmp ne, %tt_length, %origin : offset\n"
               "    %tt_sep = scf.select %tt_has, %trail_separator, %empty : buffer\n"
               "    %tt_body = func.call @join4(%instructed, %tt_sep, %trail, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)\n"
               "    %block = func.call @join4(%system_prefix, %tt_body, %suffix, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)\n")
    # no tools: the block always takes the first system message and always exists (the trail is never empty)
    text = sub(text, "    %rest = scf.select %has_instructions, %system_body, %plain_body : buffer\n",
               "    %rest = func.call @join(%system_body, %empty) : (buffer, buffer) -> (buffer)\n")
    text = sub(text, "    %instructed_length = buffer.length %instructed\n    %has_block = index.cmp ne, %instructed_length, %origin : offset\n",
               "    %instructed_length = buffer.length %instructed\n"
               "    %nt_has = index.cmp ne, %instructed_length, %origin : offset\n"
               "    %nt_sep = scf.select %nt_has, %trail_separator, %empty : buffer\n"
               "    %nt_body = func.call @join4(%instructed, %nt_sep, %trail, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)\n"
               "    %nt_length = buffer.length %nt_body\n"
               "    %has_block = index.cmp ne, %nt_length, %origin : offset\n")
    text = sub(text, "      %value = func.call @join4(%system_prefix, %instructed, %suffix, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)\n",
               "      %value = func.call @join4(%system_prefix, %nt_body, %suffix, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)\n")
    return sub(text, "  %consumed = scalar.andi %merges_system, %first_system : i1\n", "  %consumed = scalar.ori %first_system, %false : i1\n")


def patch_tools_suffix_on(text):
    """control.loom for a template whose tools block closes with other text when thinking is on (chat.tools_suffix_on,
    Dirk-Qwen3.8): tools_body takes %thinking and picks the suffix. Applied last, so earlier patches match the old
    call. Other packages' control.loom is unchanged."""
    text = sub(text, 'global.rodata.def @tools_suffix = bytes("@@HEX_TOOLS_SUFFIX@@")\n',
               'global.rodata.def @tools_suffix = bytes("@@HEX_TOOLS_SUFFIX@@")\n\n'
               f'global.rodata.def @tools_suffix_on = bytes("{hx(chat["tools_suffix_on"])}")\n')
    text = sub(text, "func.def @tools_body(%tools: buffer, %tool_fields: buffer, %tool_count: i64) -> (buffer) {\n",
               "func.def @tools_body(%tools: buffer, %tool_fields: buffer, %tool_count: i64, %thinking: i1) -> (buffer) {\n")
    text = sub(text, "  %suffix = global.load @tools_suffix : buffer\n  %newline = global.load @tool_line_prefix : buffer\n",
               "  %suffix_off = global.load @tools_suffix : buffer\n  %suffix_on = global.load @tools_suffix_on : buffer\n"
               "  %suffix = scf.select %thinking, %suffix_on, %suffix_off : buffer\n  %newline = global.load @tool_line_prefix : buffer\n")
    old = "func.call @tools_body(%tools, %tool_fields, %tool_count) : (buffer, buffer, i64) -> (buffer)"
    assert text.count(old) >= 1
    return text.replace(old, "func.call @tools_body(%tools, %tool_fields, %tool_count, %thinking) : (buffer, buffer, i64, i1) -> (buffer)")

'''
sub("\ndef patch_default_system_tools(text):\n", FUNCS + "\ndef patch_default_system_tools(text):\n")
sub('''    if name == "control" and chat.get("system_lead"):
        text = patch_system_lead(text)
''', '''    if name == "control" and chat.get("system_lead"):
        text = patch_system_lead(text)
    if name == "control" and chat.get("system_trail"):
        text = patch_system_trail(text)
''')
# applied last: find the end of the per-name patch chain (the line that writes the program)
i = s.index('    if name == "control" and chat.get("history_think_off") == "close":\n        text = patch_history_think_off(text)\n')
j = i + len('    if name == "control" and chat.get("history_think_off") == "close":\n        text = patch_history_think_off(text)\n')
s = s[:j] + '    if name == "control" and "tools_suffix_on" in chat:\n        text = patch_tools_suffix_on(text)\n' + s[j:]
open(p, "w").write(s); print("patched")
