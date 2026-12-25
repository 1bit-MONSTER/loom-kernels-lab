<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Licence of the card files in cards-v2026.50/

The card files here (`program/*.loom`, `gen/*.loom`, `model.json`, `model.json.lock`, `llm_config.json`, `weights.loom`, `info.json`, `README.md`, `REPORT.md`, `PINS.txt`, `SHA256SUMS`) are generated Loom packages and carry no per-file header: a header would change the bytes `model.json.lock` and `SHA256SUMS` pin. They are distributed under the Apache License 2.0 (../LICENSE). The chat programs (`program/control.loom`) are adapted from AMD's hrx-loom-library (Apache-2.0 WITH LLVM-exception); see ../NOTICE. The tokenizers and the GGUF checkpoints are third-party and not included.
