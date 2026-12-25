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
"""ACTSPARSE-4B steps 1-2 (CPU): training-free activation sparsity on Qwen3-4B, plain and Hadamard-rotated.

Method (our own implementation of the idea in TEAL, arXiv 2408.14690; no code taken from it): for each linear layer's
input at the four sites per block (qkv = input of q/k/v_proj, o = input of o_proj, gu = input of gate/up_proj,
down = input of down_proj) zero the entries with |x| below a per-(layer, site) threshold. Thresholds are the
s-quantiles of |x| over the calibration tokens, for s in SPARSITIES.

Rotation arm (owner 11-28): x' = R x with R = H D (D = fixed random +-1 signs, seed 0; H = normalised Walsh-Hadamard,
block-diagonal with 512-blocks where the width is not a power of two: 2560 = 5 x 512, 9728 = 19 x 512; o's 4096 is
one full block). The layer then computes W R^T sparsify(R x), i.e. the rotated weights W' = W R^T on the
sparsified rotated input; at s = 0 it is the dense model exactly (checked: arm 'rot0').

Measured per arm, against the dense BF16 model on the eval chunks (sparsity applied to EVERY position, which is
pessimistic for 'decode only'):
  * mean KLD(dense || arm) and same-top-1 %;
  * achieved element sparsity per site;
  * bytes model: per site, the fraction of contiguous input groups of g = 32/64/128/256 that are ENTIRELY below
    threshold, i.e. what a row-major block format (Q4_K: 64-input byte pairs, 256-input super-blocks) could skip.

  actsparse_study.py --model DIR --calib TXT --eval TXT --out JSON [--chunks 16 --ctx 512 --calib-tokens 1024]
"""
import argparse, json, math, time
import torch

SPARSITIES = [0.25, 0.40, 0.50, 0.60]
GROUPS = [1, 32, 64, 128, 256]
SITES = ("qkv", "o", "gu", "down")


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


class Rot:
    """R = blockdiag(H_b) @ diag(signs); apply(x) = R x, inv(y) = R^T y, along the last dim."""
    def __init__(self, width, seed):
        b = width & -width
        self.b = min(b, 512) if width != b else width
        self.H = hadamard(self.b)
        g = torch.Generator().manual_seed(seed)
        self.s = torch.randint(0, 2, (width,), generator=g).float() * 2 - 1

    def apply(self, x):
        y = (x * self.s).reshape(*x.shape[:-1], -1, self.b) @ self.H.T
        return y.reshape(x.shape)

    def inv(self, y):
        x = (y.reshape(*y.shape[:-1], -1, self.b) @ self.H).reshape(y.shape)
        return x * self.s


class State:
    def __init__(self):
        self.mode = "dense"      # dense | calib | arm
        self.rot = False
        self.s = 0.0
        self.calib = {}          # (layer, site, rot) -> list of |x| tensors
        self.thr = {}            # (layer, site, rot, s) -> float
        self.stats = {}          # (site) -> {"n": tokens, "el": sum element sparsity, "g<k>": sum all-zero group frac}


def make_hook(st, layer, site, rots):
    def hook(mod, args):
        x = args[0]
        if st.mode == "dense":
            return None
        xf = x.float().reshape(-1, x.shape[-1])
        if st.mode == "calib":
            for r in (False, True):
                srt = (rots[site].apply(xf) if r else xf).abs().flatten().sort().values  # one calibration forward:
                for s in SPARSITIES:                                                   # thresholds at once, no |x| kept
                    st.thr[(layer, site, r, s)] = srt[min(int(s * srt.numel()), srt.numel() - 1)].item()
            return None
        v = rots[site].apply(xf) if st.rot else xf
        if st.s > 0:
            t = st.thr[(layer, site, st.rot, st.s)]
            m = v.abs() < t
            v = v.masked_fill(m, 0.0)
            d = st.stats.setdefault(site, {})
            d["n"] = d.get("n", 0) + m.shape[0]
            for g in GROUPS:
                if m.shape[1] % g == 0:
                    d[f"g{g}"] = d.get(f"g{g}", 0.0) + m.reshape(m.shape[0], -1, g).all(-1).float().mean(-1).sum().item()
        out = rots[site].inv(v) if st.rot else v
        return (out.reshape(x.shape).to(x.dtype),) + tuple(args[1:])
    return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--calib", required=True)
    ap.add_argument("--eval", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=16); ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--calib-tokens", type=int, default=1024); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).eval()
    cfg = model.config
    widths = {"qkv": cfg.hidden_size, "o": cfg.num_attention_heads * cfg.head_dim, "gu": cfg.hidden_size, "down": cfg.intermediate_size}
    rots = {k: Rot(w, seed=0) for k, w in widths.items()}
    for k, r in rots.items():  # orthogonality check of the rotation itself
        x = torch.randn(4, widths[k]); assert torch.allclose(r.inv(r.apply(x)), x, atol=1e-4), k
    st = State()
    for i, blk in enumerate(model.model.layers):
        at, mlp = blk.self_attn, blk.mlp
        for mod, site in ((at.q_proj, "qkv"), (at.k_proj, "qkv"), (at.v_proj, "qkv"), (at.o_proj, "o"),
                          (mlp.gate_proj, "gu"), (mlp.up_proj, "gu"), (mlp.down_proj, "down")):
            # q/k/v (and gate/up) share an input: calibrate it once (q_proj, gate_proj), mask identically for all three
            h = make_hook(st, i, site, rots)
            if mod in (at.k_proj, at.v_proj, mlp.up_proj):
                h = (lambda hh: (lambda m, ar: None if st.mode == "calib" else hh(m, ar)))(h)
            mod.register_forward_pre_hook(h)
    t0 = time.time()
    # ---- calibration
    cid = tok(open(a.calib).read(), return_tensors="pt").input_ids[:, : a.calib_tokens]
    st.mode = "calib"
    with torch.no_grad():
        model(cid)
    print(f"calibrated on {cid.shape[1]} tokens in {time.time() - t0:.0f} s", flush=True)
    # ---- eval
    ids = tok(open(a.eval).read(), return_tensors="pt").input_ids[0]
    arms = [("rot0", True, 0.0)] + [(f"plain{int(s*100)}", False, s) for s in SPARSITIES] + [(f"rot{int(s*100)}", True, s) for s in SPARSITIES]
    res = {n: {"kld": 0.0, "top1": 0, "n": 0} for n, _, _ in arms}
    stats = {n: {} for n, _, _ in arms}
    for c in range(a.chunks):
        x = ids[c * a.ctx: (c + 1) * a.ctx][None]
        with torch.no_grad():
            st.mode = "dense"; lp = torch.log_softmax(model(x).logits[0].float(), -1)
            for n, r, s in arms:
                st.mode, st.rot, st.s, st.stats = "arm", r, s, {}
                lq = torch.log_softmax(model(x).logits[0].float(), -1)
                res[n]["kld"] += (lp.exp() * (lp - lq)).sum(-1).sum().item()
                res[n]["top1"] += (lp.argmax(-1) == lq.argmax(-1)).sum().item(); res[n]["n"] += lp.shape[0]
                for site, d in st.stats.items():
                    acc = stats[n].setdefault(site, {})
                    for k, v in d.items(): acc[k] = acc.get(k, 0) + v
        print(f"chunk {c + 1}/{a.chunks} " + " ".join(f"{n}={res[n]['kld'] / res[n]['n']:.4f}" for n, _, _ in arms) + f" ({time.time() - t0:.0f} s)", flush=True)
        out = {"arms": {n: {"kld": res[n]["kld"] / res[n]["n"], "top1_pct": 100 * res[n]["top1"] / res[n]["n"], "tokens": res[n]["n"],
                            "sites": {site: {k: (v / d["n"] if k != "n" else v) for k, v in d.items()} for site, d in stats[n].items()}}
                        for n, _, _ in arms}, "chunks_done": c + 1, "ctx": a.ctx, "calib_tokens": int(cid.shape[1]),
               "rotation": "R = blockdiag(normalised Walsh-Hadamard, 512-blocks where not pow2) x diag(random +-1, seed 0)"}
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
