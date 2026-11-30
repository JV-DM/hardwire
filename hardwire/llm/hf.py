"""Import Hugging Face checkpoints (safetensors) into hardwire's model format.

    python -m hardwire.llm.hf convert MODEL_DIR out.npz [--tokenizer out_tok.bin] [--context 2048]

MODEL_DIR is a local copy of a Hugging Face model (config.json + *.safetensors, single file or
sharded with model.safetensors.index.json), for example from
`huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir tinyllama`.

Supported: LlamaForCausalLM (Llama 2 / 3 / 3.1 / 3.2, TinyLlama, SmolLM), MistralForCausalLM,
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

from .model import LlamaConfig, LlamaWeights, save_model

F32 = np.float32

MLA_ARCHS = ("DeepseekV3ForCausalLM", "DeepseekV2ForCausalLM")
SUPPORTED = ("LlamaForCausalLM", "MistralForCausalLM", "MixtralForCausalLM") + MLA_ARCHS
# DeepSeek-V3 and Kimi K2 (architecture DeepseekV3ForCausalLM) are accepted when every layer is dense;
# their routed-expert layers are refused, see check_config
MLA_MOE_REASON = ("its routed-expert layers use sigmoid scores with a selection bias, group-limited top-k and "
                  "a routed scaling factor, after leading dense layers; the engine's router computes a softmax "
                  "over the top-k logits in every layer (the latent attention itself is supported)")
REFUSED = {
    "Qwen2ForCausalLM": "biases on the q/k/v projections, which the engine has no adders for",
    "Qwen2MoeForCausalLM": "q/k/v biases and a sigmoid-gated shared expert",
    "Qwen3ForCausalLM": "q/k normalization inside attention",
    "GemmaForCausalLM": "GeGLU activation and (1 + w) RMSNorm",
    "Gemma2ForCausalLM": "GeGLU, logit soft-capping and alternating sliding-window layers",
    "PhiForCausalLM": "LayerNorm, biases and partial rotary embeddings",
}


# ------------------------------------------------------------------ safetensors
_DT = {"F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (np.uint16, 2), "F64": (np.float64, 8)}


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
            raise SystemExit(f"{arch} with routed experts is not supported yet: {MLA_MOE_REASON}")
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
    if sc and sc.get("rope_type", sc.get("type")) not in ("llama3", "default", None):
        raise SystemExit(f"rope scaling '{sc.get('rope_type', sc.get('type'))}' is not supported (llama3 only)")
    sw = cfg.get("sliding_window")
    if sw and sw < context:
        raise SystemExit(f"sliding window {sw} < context {context}: use --context {sw} or less")
    return arch, hd, theta, sc


# ------------------------------------------------------------------ weights
def _permute(w, heads, hd):
    """Hugging Face rotate_half row order -> adjacent-pair order, per head (llama2.c export)"""
    out_dim, in_dim = w.shape
    return w.reshape(heads, 2, hd // 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)


def convert(model_dir: str, context: int = 2048, log=print) -> LlamaWeights:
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
    eps = cfg.get("rms_norm_eps", 1e-5)
    if abs(eps - 1e-5) > 1e-12:
        log(f"note: the model uses rms_norm_eps={eps}; hardwire's float reference uses 1e-5 "
            "(the chip's integer RMSNorm has no epsilon); the difference is negligible")
    p = "model.layers.{}."
    tok_emb = st.get("model.embed_tokens.weight")
    d: Dict[str, np.ndarray] = dict(tok_emb=tok_emb, rms_final=st.get("model.norm.weight"))
    keys = dict(rms_att="input_layernorm.weight", rms_ffn="post_attention_layernorm.weight")
    for nm, k in keys.items():
        d[nm] = np.stack([st.get(p.format(l) + k) for l in range(L)])
    mla = _mla_weights(cfg, st, d, L, H) if arch in MLA_ARCHS else _gqa_weights(st, d, L, H, KV, hd)
    if E:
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
            d[nm] = np.stack([np.stack([expert(l, e, nm) for e in range(E)]) for l in range(L)])
        gate = lambda l: (st.get(p.format(l) + "block_sparse_moe.gate.weight")
                          if p.format(l) + "block_sparse_moe.gate.weight" in st else st.get(p.format(l) + "mlp.gate.weight"))
        d["wr"] = np.stack([gate(l) for l in range(L)])
    else:
        for nm, k in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
            d[nm] = np.stack([st.get(p.format(l) + f"mlp.{k}.weight") for l in range(L)])
    tied = bool(cfg.get("tie_word_embeddings", False)) or "lm_head.weight" not in st
    d["wcls"] = tok_emb if tied else st.get("lm_head.weight")
    if sc and sc.get("rope_type", sc.get("type")) == "llama3":
        d["rope_freqs"] = llama3_inv_freq(theta, hd, sc)
    if mla and sc:                       # DeepSeek uses yarn; only unscaled rope is handled here
        raise SystemExit(f"rope scaling '{sc.get('rope_type', sc.get('type'))}' is not supported for latent attention")
    c = LlamaConfig(dim, hid, L, H, KV, V, seq, n_experts=E, top_k=K, rope_theta=theta, **mla)
    W = LlamaWeights(c, {k: np.ascontiguousarray(v, dtype=F32) for k, v in d.items()})
    if not tied and not np.array_equal(W.wcls, W.tok_emb):
        log("note: embedding and classifier are separate tables (tie_word_embeddings = false). "
            "The chip stores them as two int8 tables.")
    return W


def _gqa_weights(st, d, L, H, KV, hd):
    p = "model.layers.{}."
    d["wq"] = np.stack([_permute(st.get(p.format(l) + "self_attn.q_proj.weight"), H, hd) for l in range(L)])
    d["wk"] = np.stack([_permute(st.get(p.format(l) + "self_attn.k_proj.weight"), KV, hd) for l in range(L)])
    d["wv"] = np.stack([st.get(p.format(l) + "self_attn.v_proj.weight") for l in range(L)])
    d["wo"] = np.stack([st.get(p.format(l) + "self_attn.o_proj.weight") for l in range(L)])
    return {}


def _rope_rows(w, groups, nd, rd):
    """rows of `groups` blocks [nd non-rotary | rd rotary]: rotate_half order -> adjacent pairs"""
    w = w.reshape(groups, nd + rd, -1).copy()
    w[:, nd:] = w[:, nd:].reshape(groups, 2, rd // 2, -1).transpose(0, 2, 1, 3).reshape(groups, rd, -1)
    return w.reshape(groups * (nd + rd), -1)


def _mla_weights(cfg, st, d, L, H):
    """DeepSeek-V2/V3 latent attention -> hardwire's MLA format (see model.FloatLlama._mla)"""
    p = "model.layers.{}.self_attn."
    nd, rd, vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    C, ql = cfg["kv_lora_rank"], cfg.get("q_lora_rank") or 0
    inter = cfg.get("rope_interleave", True)      # True: the checkpoint's rotary rows are already in pairs
    fix = (lambda w, g, n: w) if inter else (lambda w, g, n: _rope_rows(w, g, n, rd))
    g = lambda l, k: st.get(p.format(l) + k)
    if ql:
        d["wqa"] = np.stack([g(l, "q_a_proj.weight") for l in range(L)])
        d["q_norm"] = np.stack([g(l, "q_a_layernorm.weight") for l in range(L)])
        d["wqb"] = np.stack([fix(g(l, "q_b_proj.weight"), H, nd) for l in range(L)])
    else:
        d["wqb"] = np.stack([fix(g(l, "q_proj.weight"), H, nd) for l in range(L)])
    d["wkva"] = np.stack([fix(g(l, "kv_a_proj_with_mqa.weight"), 1, C) for l in range(L)])
    d["kv_norm"] = np.stack([g(l, "kv_a_layernorm.weight") for l in range(L)])
    d["wkvb"] = np.stack([g(l, "kv_b_proj.weight") for l in range(L)])
    d["wo"] = np.stack([g(l, "o_proj.weight") for l in range(L)])
    return dict(q_lora=ql, kv_lora=C, rope_dim=rd, nope_dim=nd, v_dim=vd, attn_scale=(nd + rd) ** -0.5)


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
    c.add_argument("out", help="output .npz")
    c.add_argument("--tokenizer", help="also write a llama2.c-format tokenizer .bin here")
    c.add_argument("--context", type=int, default=2048, help="context length (KV cache) of the chip")
    a = ap.parse_args(argv)
    W = convert(a.model_dir, a.context)
    save_model(a.out, W)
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
