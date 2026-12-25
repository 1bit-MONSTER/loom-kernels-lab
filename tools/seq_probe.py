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
# seq_probe.py URL OUT.json: the flint activation-overflow / stale-slot sequence (engine#1539, #1962, docs/hrx.md
# "all-NaN logits after a large expert activation") against one running arm, greedy, in order on the same server:
#   1 a ~485-token prompt just under flint's 513-token sliding window (60 x " lorem ipsum dolor sit amet")
#   2 an ordinary ~22-token question
#   3 a short request, then 4 the same short request again
# PASS when every request is HTTP 200 with non-empty text and 3 == 4 (a stale NaN row shows up as an error, an empty or
# garbage reply, or a short request that answers differently from its repeat). Logs each reply's finish_reason.
import json, sys, time, urllib.request

url, out = sys.argv[1].rstrip('/'), sys.argv[2]
model = json.load(urllib.request.urlopen(url + '/v1/models', timeout=30))['data'][0]['id']
SEQ = [('long', 'warm up the decode and prefill shapes' + ' lorem ipsum dolor sit amet' * 60, 8),
       ('22tok', 'In one sentence, what does a binary search do, and why is it faster than a linear scan?', 32),
       ('short', 'Say hello.', 8), ('short-repeat', 'Say hello.', 8)]
rows, ok = [], True
for tag, text, n in SEQ:
    body = {'model': model, 'messages': [{'role': 'user', 'content': text}], 'max_tokens': n, 'temperature': 0,
            'chat_template_kwargs': {'enable_thinking': False}}
    t = time.time()
    try:
        req = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        ch = r['choices'][0]; content = ch['message'].get('content') or ''
        row = {'tag': tag, 'http': 200, 'content': content, 'finish': ch.get('finish_reason'), 'secs': round(time.time() - t, 2)}
    except Exception as e:  # noqa: BLE001
        row = {'tag': tag, 'http': getattr(e, 'code', None), 'error': f'{type(e).__name__}: {e}'[:300]}
    if row.get('http') != 200 or not row.get('content', '').strip():
        ok = False
    rows.append(row)
    print(tag, json.dumps(row)[:200])
same = len(rows) == 4 and rows[2].get('content') == rows[3].get('content')
ok = ok and same
json.dump({'model': model, 'rows': rows, 'short_equals_repeat': same, 'pass': ok}, open(out, 'w'), indent=1)
print('seq_probe', 'PASS' if ok else 'FAIL', '(short == repeat)' if same else '(short != repeat)')
sys.exit(0 if ok else 1)
