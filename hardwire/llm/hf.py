"""Import Hugging Face checkpoints (safetensors) into hardwire's model format.

    python -m hardwire.llm.hf convert MODEL_DIR out.npz [--tokenizer out_tok.bin] [--context 2048]

MODEL_DIR is a local copy of a Hugging Face model (config.json + *.safetensors, single file or
sharded with model.safetensors.index.json), for example from
`huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir tinyllama`.

Supported: LlamaForCausalLM (Llama 2 / 3 / 3.1 / 3.2, TinyLlama, SmolLM), MistralForCausalLM and
MinistralForCausalLM (sliding-window attention, one window or alternating local / full layers),
MixtralForCausalLM, and DeepseekV3ForCausalLM / DeepseekV2ForCausalLM (multi-head latent attention)
when every layer has a dense FFN. Everything else is refused with the reason (see REFUSED).

Conversions done here:
  * rotary embeddings: Hugging Face rotates the two halves of each head (rotate_half); hardwire,
    like llama2.c, rotates adjacent pairs (2j, 2j+1). The rows of q_proj and k_proj are permuted
    per head so both give the same attention scores;
  * Llama 3 scaled rope ("llama3" rope type) becomes an explicit frequency table (rope_freqs);
  * latent attention (DeepSeek-V2/V3, Kimi K2) keeps its weights as they are (q_a / q_b / kv_a /
    kv_b / o projections); with rope_interleave the rotary part already uses adjacent pairs,
    otherwise its rows are permuted like q_proj;
  * Mixtral experts become the (layers, experts, ...) arrays of hardwire's mixture-of-experts
    format; Mixtral's gating (softmax over all logits, keep top-k, renormalize) equals hardwire's
    softmax over the top-k logits.

No torch needed: safetensors are read with numpy (f32, f16 and bf16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from typing import Dict, List

import numpy as np

from .model import LlamaConfig, LlamaWeights, hf_layer_windows, save_model

F32 = np.float32

MLA_ARCHS = ("DeepseekV3ForCausalLM", "DeepseekV2ForCausalLM")
SUPPORTED = ("LlamaForCausalLM", "MistralForCausalLM", "MinistralForCausalLM", "MixtralForCausalLM") + MLA_ARCHS
# DeepSeek-V3 and Kimi K2 (architecture DeepseekV3ForCausalLM): latent attention, leading dense layers,
# routed experts with sigmoid scores + selection bias, group-limited top-k, routed scaling factor
MLA_MOE_REASON = ("the engine's softmax router equals a softmax over all experts only when the k gates are "
                  "renormalized (norm_topk_prob) and the top-k is not group-limited")
REFUSED = {
    "Qwen2ForCausalLM": "biases on the q/k/v projections, which the engine has no adders for",
    "Qwen2MoeForCausalLM": "q/k/v biases and a sigmoid-gated shared expert",
    "Qwen3ForCausalLM": "q/k normalization inside attention",
    "GemmaForCausalLM": "GeGLU activation and (1 + w) RMSNorm",
    "Gemma2ForCausalLM": "GeGLU activation, (1 + w) RMSNorm and logit soft-capping",
    "PhiForCausalLM": "LayerNorm, biases and partial rotary embeddings",
}


# ------------------------------------------------------------------ safetensors
_DT = {"F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (np.uint16, 2), "F64": (np.float64, 8),
       "F8_E4M3": (np.uint8, 1)}


def _e4m3_table():
    """float8 e4m3fn -> float32 (no infinities; 0x7f / 0xff are NaN)"""
    t = np.zeros(256, np.float32)
    for b in range(256):
        sgn, ex, man = b >> 7, (b >> 3) & 15, b & 7
        v = (man / 8.0) * 2.0 ** -6 if ex == 0 else (1 + man / 8.0) * 2.0 ** (ex - 7)
        t[b] = np.nan if (b & 0x7F) == 0x7F else (-v if sgn else v)
    return t


E4M3 = _e4m3_table()


class SafeTensors:
    """Lazy reader for one or more .safetensors files (memory-mapped, no torch)."""

    def __init__(self, model_dir: str):
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            files = sorted(set(json.load(open(idx))["weight_map"].values()))
        else:
            files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
        if not files:
            raise SystemExit(f"{model_dir}: no .safetensors files (PyTorch .bin checkpoints are not supported; "
                             "re-save with safetensors)")
        self.where = {}
        for f in files:
            path = os.path.join(model_dir, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.where[k] = (mm, 8 + n, v)

    def __contains__(self, k):
        return k in self.where

    def keys(self):
        return self.where.keys()

    def get(self, k) -> np.ndarray:
        if k not in self.where:
            raise KeyError(f"tensor {k} not found in the checkpoint")
        mm, base, v = self.where[k]
        dt = v["dtype"]
        if dt not in _DT:
            raise SystemExit(f"tensor {k}: dtype {dt} not supported (f32, f16, bf16)")
        a, b = v["data_offsets"]
        raw = np.frombuffer(mm[base + a:base + b], dtype=_DT[dt][0]).reshape(v["shape"])
        if dt == "BF16":                                   # bfloat16 = top 16 bits of a float32
            return (raw.astype(np.uint32) << 16).view(np.float32)
        if dt == "F8_E4M3":
            # DeepSeek-V3 / Kimi K2 release format: fp8 weights with one float scale per 128 x 128
            # block, stored as `<name>_scale_inv` (the multiplier that restores the weight)
            w = E4M3[raw]
            sk = k + "_scale_inv"
            if sk in self.where:
                sc = self.get(sk)
                r, c = w.shape
                br, bc = -(-r // sc.shape[0]), -(-c // sc.shape[1])
                w = w * np.repeat(np.repeat(sc, br, 0)[:r], bc, 1)[:, :c]
            return w.astype(F32)
        return raw.astype(F32)


# ------------------------------------------------------------------ config
def _rope(cfg: dict):
    """(theta, rope parameters) from either the old (rope_theta/rope_scaling) or the
    transformers 5 (rope_parameters) layout"""
    rp = cfg.get("rope_parameters") or {}
    theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    sc = cfg.get("rope_scaling") or (rp if rp.get("rope_type", "default") != "default" else None)
    return theta, sc


def llama3_inv_freq(theta, head_dim, sc):
    """Llama 3 / 3.1 / 3.2 scaled rotary frequencies (as transformers' _compute_llama3_parameters)"""
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    factor, lo, hi = sc["factor"], sc["low_freq_factor"], sc["high_freq_factor"]
    old = sc["original_max_position_embeddings"]
    lo_wl, hi_wl = old / lo, old / hi
    wl = 2 * math.pi / inv
    out = np.where(wl > lo_wl, inv / factor, inv)
    smooth = (old / wl - lo) / (hi - lo)
    smoothed = (1 - smooth) * out / factor + smooth * out
    medium = ~(wl < hi_wl) & ~(wl > lo_wl)
    return np.where(medium, smoothed, out).astype(F32)


def check_config(cfg: dict, context: int):
    """raise SystemExit with the reason if the engine cannot run this model"""
    arch = (cfg.get("architectures") or ["?"])[0]
    if arch in REFUSED:
        raise SystemExit(f"{arch} is not supported yet: {REFUSED[arch]}")
    if arch not in SUPPORTED:
        raise SystemExit(f"{arch} is not supported (supported: {', '.join(SUPPORTED)})")
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise SystemExit("models with biases on the projections are not supported")
    if cfg.get("hidden_act", "silu") != "silu":
        raise SystemExit(f"activation {cfg['hidden_act']} is not supported (SwiGLU / silu only)")
    dim, H = cfg["hidden_size"], cfg["num_attention_heads"]
    hd = cfg.get("head_dim") or dim // H
    if arch in MLA_ARCHS:
        n_routed = cfg.get("n_routed_experts") or 0
        if n_routed and int(cfg.get("first_k_dense_replace", 0)) < cfg["num_hidden_layers"]:
            if arch == "DeepseekV3ForCausalLM":
                if cfg.get("scoring_func", "sigmoid") != "sigmoid":
                    raise SystemExit(f"scoring_func {cfg.get('scoring_func')} is not supported (sigmoid)")
                if n_routed % (cfg.get("n_group") or 1):
                    raise SystemExit("n_routed_experts must be a multiple of n_group")
            else:      # DeepSeek-V2: softmax over all experts, top-k; equal to ours only when renormalized
                if cfg.get("topk_method", "greedy") != "greedy" or not cfg.get("norm_topk_prob", False):
                    raise SystemExit(f"{arch} routing (topk_method {cfg.get('topk_method')}, norm_topk_prob "
                                     f"{cfg.get('norm_topk_prob')}) is not supported: {MLA_MOE_REASON}")
        for nm in ("kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"):
            if cfg[nm] % 8:
                raise SystemExit(f"{nm} = {cfg[nm]} is not a multiple of 8")
        if (cfg.get("q_lora_rank") or 0) % 8:
            raise SystemExit(f"q_lora_rank = {cfg['q_lora_rank']} is not a multiple of 8")
    elif hd * H != dim:
        raise SystemExit(f"head_dim {hd} x {H} heads != hidden size {dim}: the engine needs q width = hidden size")
    if hd % 8 and arch not in MLA_ARCHS:
        raise SystemExit(f"head_dim {hd} is not a multiple of 8")
    theta, sc = _rope(cfg)
    kind = sc.get("rope_type", sc.get("type")) if sc else None
    if kind not in ("llama3", "default", None) and not (kind == "yarn" and arch in MLA_ARCHS):
        raise SystemExit(f"rope scaling '{kind}' is not supported (llama3; yarn for latent attention)")
    for w in hf_layer_windows(cfg, cfg["num_hidden_layers"]):
        if w and w < context and w % 8:
            raise SystemExit(f"sliding window {w} must be a multiple of 8")
    return arch, hd, theta, sc


# ------------------------------------------------------------------ weights
def _permute(w, heads, hd):
    """Hugging Face rotate_half row order -> adjacent-pair order, per head (llama2.c export)"""
    out_dim, in_dim = w.shape
    return w.reshape(heads, 2, hd // 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)


class _MemSink(dict):
    def stack(self, name, gen):
        self[name] = np.stack(list(gen))

    def stack_experts(self, name, layers, E, fn):
        self[name] = np.stack([np.stack([fn(l, e) for e in range(E)]) for l in layers])

    def finish(self, c, tied):
        return LlamaWeights(c, {k: np.ascontiguousarray(v, dtype=F32) for k, v in self.items()})


class _DirSink:
    """writes the converted model straight to a model directory, one layer (or expert) at a time"""

    def __init__(self, path, dtype):
        from .model import ModelWriter
        self.w = ModelWriter(path, dtype)
        self.keys = set()

    def __setitem__(self, name, a):
        self.w.put(name, a)
        self.keys.add(name)

    def __contains__(self, name):
        return name in self.keys

    def stack(self, name, gen):
        self.w.stack(name, gen)
        self.keys.add(name)

    def stack_experts(self, name, layers, E, fn):
        d = os.path.join(self.w.path, name)
        os.makedirs(d, exist_ok=True)
        n = 0
        for i, l in enumerate(layers):
            mm = None
            for e in range(E):
                a = fn(l, e)
                if mm is None:
                    mm = np.lib.format.open_memmap(os.path.join(d, f"{i:05d}.npy"), "w+", self.w.dtype, (E,) + a.shape)
                mm[e] = a
            mm.flush()
            del mm
            n += 1
        self.w.meta[name] = n
        self.keys.add(name)

    def finish(self, c, tied):
        return self.w.close(c, tied)


def convert(model_dir: str, context: int = 2048, log=print, out: str = None, dtype=np.float16) -> LlamaWeights:
    """out: write a model directory (memory-mapped layers; for models bigger than memory) instead of
    returning everything in memory"""
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    cfg = cfg.get("text_config", cfg)
    seq = min(int(cfg.get("max_position_embeddings", context)), context)
    arch, hd, theta, sc = check_config(cfg, seq)
    st = SafeTensors(model_dir)
    dim, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    H, KV = cfg["num_attention_heads"], cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
    hid, V = cfg["intermediate_size"], cfg["vocab_size"]
    E = cfg.get("num_local_experts", 0) if arch == "MixtralForCausalLM" else 0
    K = cfg.get("num_experts_per_tok", 0) if E else 0
    ds_moe = arch in MLA_ARCHS and (cfg.get("n_routed_experts") or 0) and \
        int(cfg.get("first_k_dense_replace", 0)) < L
    eps = cfg.get("rms_norm_eps", 1e-5)
    if abs(eps - 1e-5) > 1e-12:
        log(f"note: the model uses rms_norm_eps={eps}; hardwire's float reference uses 1e-5 "
            "(the chip's integer RMSNorm has no epsilon); the difference is negligible")
    p = "model.layers.{}."
    tok_emb = st.get("model.embed_tokens.weight")
    d = _DirSink(out, dtype) if out else _MemSink()
    d["tok_emb"] = tok_emb
    d["rms_final"] = st.get("model.norm.weight")
    keys = dict(rms_att="input_layernorm.weight", rms_ffn="post_attention_layernorm.weight")
    for nm, k in keys.items():
        d.stack(nm, (st.get(p.format(l) + k) for l in range(L)))
    mla = _mla_weights(cfg, st, d, L, H, sc, theta) if arch in MLA_ARCHS else _gqa_weights(st, d, L, H, KV, hd)
    moe_kw = {}
    if ds_moe:
        moe_kw = _deepseek_moe(cfg, st, d, L, arch)
        E, K = moe_kw.pop("E"), moe_kw.pop("K")
    elif arch in MLA_ARCHS:
        for nm, k in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
            d.stack(nm, (st.get(p.format(l) + f"mlp.{k}.weight") for l in range(L)))
    if E and not ds_moe:
        def expert(l, e, nm):
            old = p.format(l) + f"block_sparse_moe.experts.{e}.{nm}.weight"
            if old in st:
                return st.get(old)
            # transformers >= 5 fused layout: gate_up_proj (E, 2*hid, dim), down_proj (E, dim, hid)
            base = p.format(l) + "mlp.experts."
            if nm == "w2":
                return st.get(base + "down_proj")[e]
            gu = st.get(base + "gate_up_proj")[e]
            return gu[:hid] if nm == "w1" else gu[hid:]

        for nm in ("w1", "w2", "w3"):
            d.stack_experts(nm, range(L), E, lambda l, e, nm=nm: expert(l, e, nm))
        gate = lambda l: (st.get(p.format(l) + "block_sparse_moe.gate.weight")
                          if p.format(l) + "block_sparse_moe.gate.weight" in st else st.get(p.format(l) + "mlp.gate.weight"))
        d.stack("wr", (gate(l) for l in range(L)))
    elif arch not in MLA_ARCHS:
        for nm, k in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
            d.stack(nm, (st.get(p.format(l) + f"mlp.{k}.weight") for l in range(L)))
    tied = bool(cfg.get("tie_word_embeddings", False)) or "lm_head.weight" not in st
    if not tied:
        d["wcls"] = st.get("lm_head.weight")
    elif not out:
        d["wcls"] = tok_emb
    if sc and sc.get("rope_type", sc.get("type")) == "llama3":
        d["rope_freqs"] = llama3_inv_freq(theta, hd, sc)
    if mla.get("rope_freqs") is not None:
        d["rope_freqs"] = mla.pop("rope_freqs")
    mla.pop("rope_freqs", None)
    c = LlamaConfig(dim, hid, L, H, KV, V, seq, n_experts=E, top_k=K, rope_theta=theta, **mla, **moe_kw)
    # sliding-window attention (Mistral, Ministral, Mixtral): windows shorter than the context only
    c.layer_windows = tuple(w if w and w < seq else 0 for w in hf_layer_windows(cfg, L))
    if not any(c.layer_windows):
        c.layer_windows = ()
    W = d.finish(c, tied)
    if not tied:
        log("note: embedding and classifier are separate tables (tie_word_embeddings = false). "
            "The chip stores them as two int8 tables.")
    return W


def _gqa_weights(st, d, L, H, KV, hd):
    p = "model.layers.{}."
    d.stack("wq", (_permute(st.get(p.format(l) + "self_attn.q_proj.weight"), H, hd) for l in range(L)))
    d.stack("wk", (_permute(st.get(p.format(l) + "self_attn.k_proj.weight"), KV, hd) for l in range(L)))
    d.stack("wv", (st.get(p.format(l) + "self_attn.v_proj.weight") for l in range(L)))
    d.stack("wo", (st.get(p.format(l) + "self_attn.o_proj.weight") for l in range(L)))
    return {}


def _rope_rows(w, groups, nd, rd):
    """rows of `groups` blocks [nd non-rotary | rd rotary]: rotate_half order -> adjacent pairs"""
    w = w.reshape(groups, nd + rd, -1).copy()
    w[:, nd:] = w[:, nd:].reshape(groups, 2, rd // 2, -1).transpose(0, 2, 1, 3).reshape(groups, rd, -1)
    return w.reshape(groups * (nd + rd), -1)


def yarn_inv_freq(theta, dim, sc, max_pos):
    """YaRN rotary frequencies and cos/sin factor (as transformers' _compute_yarn_parameters)"""
    factor = sc.get("factor") or max_pos / sc["original_max_position_embeddings"]
    gm = lambda s_, m=1.0: 1.0 if s_ <= 1 else 0.1 * m * math.log(s_) + 1.0
    af = sc.get("attention_factor")
    if af is None:
        ms, msa = sc.get("mscale"), sc.get("mscale_all_dim")
        af = gm(factor, ms) / gm(factor, msa) if (ms and msa) else gm(factor)
    bf, bs = sc.get("beta_fast") or 32, sc.get("beta_slow") or 1
    old = sc["original_max_position_embeddings"]
    cd = lambda rot: (dim * math.log(old / (rot * 2 * math.pi))) / (2 * math.log(theta))
    lo, hi = cd(bf), cd(bs)
    if sc.get("truncate", True):
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, dim - 1)
    if lo == hi:
        hi += 0.001
    pos = theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - lo) / (hi - lo), 0, 1)
    ext = 1 - ramp
    inv = (1.0 / (factor * pos)) * (1 - ext) + (1.0 / pos) * ext
    return inv.astype(F32), float(af), float(factor)


def _deepseek_moe(cfg, st, d, L, arch):
    """DeepSeek-V2/V3 / Kimi K2 expert layers -> hardwire's format (dense FFNs of the first layers in
    dw1/dw2/dw3; experts, router, bias and shared experts of the others indexed from first_dense)"""
    p = "model.layers.{}.mlp."
    fd, E, K = int(cfg.get("first_k_dense_replace", 0)), cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    S, mh = cfg.get("n_shared_experts") or 0, cfg["moe_intermediate_size"]
    if fd:
        for nm, k in (("dw1", "gate_proj"), ("dw2", "down_proj"), ("dw3", "up_proj")):
            d.stack(nm, (st.get(p.format(l) + f"{k}.weight") for l in range(fd)))

    def expert(l, e, nm):
        k = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}[nm]
        old = p.format(l) + f"experts.{e}.{k}.weight"
        if old in st:
            return st.get(old)
        if nm == "w2":
            return st.get(p.format(l) + "experts.down_proj")[e]
        gu = st.get(p.format(l) + "experts.gate_up_proj")[e]
        return gu[:mh] if nm == "w1" else gu[mh:]

    ls = range(fd, L)
    for nm in ("w1", "w2", "w3"):
        d.stack_experts(nm, ls, E, lambda l, e, nm=nm: expert(l, e, nm))
    d.stack("wr", (st.get(p.format(l) + "gate.weight") for l in ls))
    if S:     # one shared MLP of width S * mh = S experts of width mh (SwiGLU is separable by hidden unit)
        g = lambda l, k: st.get(p.format(l) + f"shared_experts.{k}.weight")
        d.stack("ws1", (g(l, "gate_proj").reshape(S, mh, -1) for l in ls))
        d.stack("ws3", (g(l, "up_proj").reshape(S, mh, -1) for l in ls))
        d.stack("ws2", (g(l, "down_proj").reshape(-1, S, mh).transpose(1, 0, 2) for l in ls))
    kw = dict(E=E, K=K, n_shared=S, first_dense=fd, moe_hidden=mh,
              route_scale=float(cfg.get("routed_scaling_factor") or 1.0))
    if arch == "DeepseekV3ForCausalLM":
        bk = p.format(fd) + "gate.e_score_correction_bias"
        if bk in st:
            d.stack("rbias", (st.get(p.format(l) + "gate.e_score_correction_bias") for l in ls))
        kw.update(router="sigmoid", norm_topk=bool(cfg.get("norm_topk_prob", True)),
                  n_group=int(cfg.get("n_group") or 1), topk_group=int(cfg.get("topk_group") or 1))
    return kw


def _mla_weights(cfg, st, d, L, H, sc=None, theta=10000.0):
    """DeepSeek-V2/V3 latent attention -> hardwire's MLA format (see model.FloatLlama._mla)"""
    p = "model.layers.{}.self_attn."
    nd, rd, vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    C, ql = cfg["kv_lora_rank"], cfg.get("q_lora_rank") or 0
    inter = cfg.get("rope_interleave", True)      # True: the checkpoint's rotary rows are already in pairs
    scale, freqs, af = (nd + rd) ** -0.5, None, 1.0
    if sc and sc.get("rope_type", sc.get("type")) == "yarn":
        freqs, af, factor = yarn_inv_freq(theta, rd, sc, cfg.get("max_position_embeddings", 4096))
        msa = sc.get("mscale_all_dim", 0)
        if msa:
            m = 0.1 * msa * math.log(factor) + 1.0 if factor > 1 else 1.0
            scale *= m * m

    def fix(w, g_, n_):
        if not inter:
            w = _rope_rows(w, g_, n_, rd)
        if abs(af - 1.0) > 1e-9:    # cos/sin factor: scales q_pe and k_pe, fold it into their rows
            w = w.reshape(g_, n_ + rd, -1).copy()
            w[:, n_:] *= F32(af)
            w = w.reshape(g_ * (n_ + rd), -1)
        return w
    g = lambda l, k: st.get(p.format(l) + k)
    if ql:
        d.stack("wqa", (g(l, "q_a_proj.weight") for l in range(L)))
        d.stack("q_norm", (g(l, "q_a_layernorm.weight") for l in range(L)))
        d.stack("wqb", (fix(g(l, "q_b_proj.weight"), H, nd) for l in range(L)))
    else:
        d.stack("wqb", (fix(g(l, "q_proj.weight"), H, nd) for l in range(L)))
    d.stack("wkva", (fix(g(l, "kv_a_proj_with_mqa.weight"), 1, C) for l in range(L)))
    d.stack("kv_norm", (g(l, "kv_a_layernorm.weight") for l in range(L)))
    d.stack("wkvb", (g(l, "kv_b_proj.weight") for l in range(L)))
    d.stack("wo", (g(l, "o_proj.weight") for l in range(L)))
    return dict(q_lora=ql, kv_lora=C, rope_dim=rd, nope_dim=nd, v_dim=vd, attn_scale=scale, rope_freqs=freqs)


# ------------------------------------------------------------------ tokenizer
def _bytes_to_unicode():
    """GPT-2 byte-level BPE alphabet: byte -> printable character"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def convert_tokenizer(model_dir: str, out: str, vocab_size: int, log=print) -> dict:
    """tokenizer.json (BPE) -> llama2.c tokenizer.bin. Returns facts about it (byte-level or not,
    bos/eos ids). SentencePiece-style vocabularies (Llama 2, TinyLlama, Mistral) encode and decode
    as with llama2.c; byte-level ones (Llama 3, SmolLM) decode exactly, but encoding with the
    llama2.c merge loop is approximate (no regex pre-splitting, a leading space is added)."""
    tj = json.load(open(os.path.join(model_dir, "tokenizer.json")))
    m = tj["model"]
    if m.get("type") != "BPE":
        raise SystemExit(f"tokenizer type {m.get('type')} not supported (BPE only)")
    vocab = dict(m["vocab"])
    for t in tj.get("added_tokens", []):
        vocab[t["content"]] = t["id"]
    merges = m.get("merges", [])
    merged = {}
    for r, mg in enumerate(merges):
        a, b = mg.split(" ", 1) if isinstance(mg, str) else mg
        merged.setdefault(a + b, r)
    byte_level = any(p.get("type") == "ByteLevel" for p in _walk(tj.get("pre_tokenizer"))) or \
        any(p.get("type") == "ByteLevel" for p in _walk(tj.get("decoder")))
    dec = {v: k for k, v in _bytes_to_unicode().items()}
    pieces: List[bytes] = [b""] * vocab_size
    scores = [0.0] * vocab_size
    for tok, i in vocab.items():
        if i >= vocab_size:
            continue
        if byte_level:
            try:
                bts = bytes(dec[ch] for ch in tok)
            except KeyError:                               # special tokens like <|begin_of_text|>
                bts = tok.encode("utf-8")
        else:
            bts = tok.replace("▁", " ").encode("utf-8")
        pieces[i] = bts
        scores[i] = -float(merged[tok]) if tok in merged else -1e9
    with open(out, "wb") as f:
        f.write(struct.pack("i", max(len(p) for p in pieces)))
        for p, s in zip(pieces, scores):
            f.write(struct.pack("fi", s, len(p)))
            f.write(p)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    info = dict(byte_level=byte_level, bos_id=cfg.get("bos_token_id"), eos_id=cfg.get("eos_token_id"),
                vocab_size=vocab_size)
    json.dump(info, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    if not byte_level and any(vocab.get(f"<0x{b:02X}>") != b + 3 for b in range(256)):
        log("note: the vocabulary has no byte-fallback tokens <0x00>..<0xFF> at ids 3..258; characters "
            "outside the vocabulary cannot be encoded")
    if byte_level:
        log("note: byte-level BPE tokenizer: decoding is exact; prompt encoding by the llama2.c merge loop "
            "is approximate (feed token ids for exact prompts)")
    if info["bos_id"] not in (None, 1):
        log(f"note: the beginning-of-text token is {info['bos_id']}, not 1")
    return info


def _walk(node):
    if not node:
        return
    yield node
    for k in ("pretokenizers", "decoders", "normalizers"):
        for c in node.get(k, []) or []:
            yield from _walk(c)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hardwire.llm.hf",
                                 description="Convert a local Hugging Face checkpoint for hardwire.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="safetensors checkpoint folder -> hardwire .npz (+ tokenizer)")
    c.add_argument("model_dir")
    c.add_argument("out", help="output: a .npz file, or a model directory (streamed layer by layer; for big models)")
    c.add_argument("--dtype", choices=("f16", "f32"), default="f16", help="storage of a model directory")
    c.add_argument("--tokenizer", help="also write a llama2.c-format tokenizer .bin here")
    c.add_argument("--context", type=int, default=2048, help="context length (KV cache) of the chip")
    a = ap.parse_args(argv)
    if a.out.endswith(".npz"):
        W = convert(a.model_dir, a.context)
        save_model(a.out, W)
    else:      # a model directory, written layer by layer (any size: Kimi K2 included)
        W = convert(a.model_dir, a.context, out=a.out, dtype=np.float16 if a.dtype == "f16" else np.float32)
    c_ = W.cfg
    kind = f"{c_.n_experts} experts, top-{c_.top_k}" if c_.n_experts else "dense"
    if c_.mla:
        kind += f", latent attention (kv_lora {c_.kv_lora}, rope {c_.rope_dim})"
    print(f"{a.out}: {W.n_params():,} parameters, {c_.n_layers} layers, dim {c_.dim}, {kind}, "
          f"context {c_.seq_len}, rope theta {c_.rope_theta:g}"
          + (" (llama3 scaled)" if getattr(W, "rope_freqs", None) is not None else ""))
    if a.tokenizer:
        convert_tokenizer(a.model_dir, a.tokenizer, c_.vocab_size)
        print(f"{a.tokenizer}: {c_.vocab_size} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
