---
base_model: bartowski/granite-3.1-1b-a400m-instruct-GGUF
license: mit
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- loom-reference-set
- loom-target-set
---

# granite-3.1-1b-a400m-instruct (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [bartowski/granite-3.1-1b-a400m-instruct-GGUF](https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF) (`granite-3.1-1b-a400m-instruct-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with [loom-next](https://github.com/loom-fun/loom-next) (the generator alone, no LLM in the loop). Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-draft/bartowski-granite-3.1-1b-a400m-instruct-loom:chat --materialize=copy --output=granite-3.1-1b-a400m-instruct
loom-serve --model=granite-3.1-1b-a400m-instruct '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-draft/bartowski-granite-3.1-1b-a400m-instruct-loom:chat --materialize=copy --output=granite-3.1-1b-a400m-instruct
loom-serve --model=granite-3.1-1b-a400m-instruct '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

</details>

## Send a request

In another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "granite-3.1-1b-a400m-instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline |
|---|---|---|---|---|---|
| decode tok/s, short prompt | 311.3 | 393.6 | +26 % | — | — |
| decode tok/s, 2k context | 249.7 | 301.2 | +21 % | — | — |
| decode tok/s, 32k context | 86.7 | 88.6 | +2 % | — | — |
| prefill tok/s, 1k document | 8936.4 | 17143.8 | +92 % | — | — |
| prefill tok/s, 2k document | 8329.9 | 16673.2 | +100 % | — | — |
| prefill tok/s, 8k document | 7253.9 | 13821.5 | +91 % | — | — |
| prefill tok/s, 16k document | 5833.0 | 10045.2 | +72 % | — | — |
| prefill tok/s, 32k document | 4002.5 | 6479.2 | +62 % | — | — |
| 4 streams, aggregate decode tok/s | 728.2 | 879.4 | +21 % | — | — |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-25; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 45678711145](https://github.com/loom-fun/loom-next/actions/runs/45678711145).
- Roofline: not computed.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

AMD Radeon AI PRO R9700 (gfx1201, 32 GB): the results for this package are not yet re-measured.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | — | not applicable |
| reasoning / thinking | — | not applicable |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ? | not determined |
| context size | ✅ | 131,072 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ❌ no evidence | — not yet re-measured |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ❌ no evidence | — not yet re-measured |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ❌ no evidence | — not yet re-measured |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not yet re-measured |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ❌ no evidence | — not yet re-measured |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not yet re-measured |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | — not applicable | — not yet re-measured |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not yet re-measured |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ❌ no evidence | — not yet re-measured |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ no evidence | — not yet re-measured |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not yet re-measured |

- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer (not included here: see the note at the end).
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills unknown; hrx-loom unknown; card generator `6facf9a`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [bartowski/granite-3.1-1b-a400m-instruct-GGUF](https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF) @ `940d2e1`, `granite-3.1-1b-a400m-instruct-Q4_K_M.gguf`

> **tokenizer.json is not included in this copy** (third-party file). Take the tokenizer of the same model from its upstream repository `bartowski/granite-3.1-1b-a400m-instruct-GGUF` (checkpoint: `bartowski/granite-3.1-1b-a400m-instruct-GGUF` @ `940d2e1`) and place it next to model.json before loading.
