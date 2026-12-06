"""Llama-architecture models in llama2.c format: loader, tokenizer, float reference.

The float forward pass follows llama2.c's run.c operation by operation
(float32), so greedy generation reproduces run.c's output.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

F32 = np.float32


@dataclass
class LlamaConfig:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    n_experts: int = 0         # mixture of experts: routed experts per layer (0 = dense FFN)
    top_k: int = 0             # experts used per token
    n_shared: int = 0          # always-on shared experts per layer
    rope_theta: float = 10000.0  # rotary base (Llama 3: 500000)
    # multi-head latent attention (DeepSeek-V2/V3, Kimi K2); kv_lora = 0: ordinary attention
    q_lora: int = 0            # query compression rank (0: queries straight from x)
    kv_lora: int = 0           # compressed KV latent (the only thing cached, with the rope key)
    rope_dim: int = 0          # rotary part of each query / the shared rotary key
    nope_dim: int = 0          # non-rotary part of each query / key head
    v_dim: int = 0             # value head size
    attn_scale: float = 0.0    # softmax scale (0: 1/sqrt(nope_dim + rope_dim))
    # mixture-of-experts variants (DeepSeek-V3 / Kimi K2)
    # sliding-window attention: per layer, how many most recent positions (the current one included)
    # attention sees; 0 = all of them. Mistral: one window for every layer; Gemma 2/3, gpt-oss:
    # windowed layers alternating with global ones. A windowed layer's KV cache is a ring of W entries.
    layer_windows: tuple = ()
    first_dense: int = 0       # leading layers with a dense FFN (hidden_dim); the rest use experts
    moe_hidden: int = 0        # expert / shared-expert hidden size (0: hidden_dim)
    router: str = "softmax"    # "softmax": softmax over the top-k logits (Mixtral);
    #                            "sigmoid": sigmoid scores + selection bias (DeepSeek-V3, Kimi K2)
    norm_topk: bool = True     # sigmoid router: divide the k gates by their sum
    n_group: int = 1           # sigmoid router: expert groups; only the topk_group best groups compete
    topk_group: int = 1
    route_scale: float = 1.0   # routed experts' output multiplier (routed_scaling_factor)

    @property
    def moe(self):
        return self.n_experts > 0

    @property
    def mla(self):
        return self.kv_lora > 0

    def window(self, l):
        """attention window of layer l in positions (seq_len when the layer attends to everything)"""
        w = self.layer_windows[l] if l < len(self.layer_windows) else 0
        return min(w, self.seq_len) if w else self.seq_len

    def attn_lo(self, l, pos):
        """first position layer l attends to when generating position pos"""
        return max(0, pos - self.window(l) + 1)

    def is_moe(self, l):
        return self.n_experts > 0 and l >= self.first_dense

    @property
    def expert_hidden(self):
        return self.moe_hidden or self.hidden_dim

    @property
    def mla_scale(self):
        return self.attn_scale or 1.0 / np.sqrt(self.nope_dim + self.rope_dim)

    @property
    def head_size(self):
        return self.dim // self.n_heads

    @property
    def kv_dim(self):
        return self.dim * self.n_kv_heads // self.n_heads

    @property
    def kv_mul(self):
        return self.n_heads // self.n_kv_heads


class LlamaWeights:
    def __init__(self, cfg: LlamaConfig, d: Dict[str, np.ndarray]):
        self.cfg = cfg
        self.__dict__.update(d)

    # FFN weights of layer l. Mixture-of-experts arrays are indexed by l - first_dense; the dense
    # FFNs of the first_dense leading layers of such a model are dw1/dw2/dw3.
    def dense_ffn(self, l):
        if self.cfg.n_experts:
            return self.dw1[l], self.dw2[l], self.dw3[l]
        return self.w1[l], self.w2[l], self.w3[l]

    def expert(self, l, e):
        m = l - self.cfg.first_dense
        return self.w1[m, e], self.w2[m, e], self.w3[m, e]

    def shared_expert(self, l, s):
        m = l - self.cfg.first_dense
        return self.ws1[m, s], self.ws2[m, s], self.ws3[m, s]

    def router_w(self, l):
        return self.wr[l - self.cfg.first_dense]

    def router_bias(self, l):
        rb = getattr(self, "rbias", None)
        return rb[l - self.cfg.first_dense] if rb is not None else np.zeros(self.cfg.n_experts, F32)

    def n_params(self):
        c = self.cfg
        dense = 3 * c.dim * c.hidden_dim
        moe = (c.n_experts + c.n_shared) * 3 * c.dim * c.expert_hidden + c.n_experts * c.dim
        ffn_total = sum(moe if c.is_moe(l) else dense for l in range(c.n_layers))
        if c.mla:
            H = c.n_heads
            att = ((c.q_lora * c.dim + c.q_lora + H * (c.nope_dim + c.rope_dim) * c.q_lora) if c.q_lora
                   else H * (c.nope_dim + c.rope_dim) * c.dim)
            att += (c.kv_lora + c.rope_dim) * c.dim + c.kv_lora + H * (c.nope_dim + c.v_dim) * c.kv_lora \
                + c.dim * H * c.v_dim
        else:
            att = 2 * c.dim * c.dim + 2 * c.dim * c.kv_dim
        n = c.vocab_size * c.dim + c.n_layers * (2 * c.dim + att) + ffn_total + c.dim
        if not np.array_equal(getattr(self, "wcls", self.tok_emb), self.tok_emb):
            n += c.vocab_size * c.dim
        return int(round(n))


def load_llama2c(path: str) -> LlamaWeights:
    raw = open(path, "rb").read()
    hdr = struct.unpack("7i", raw[:28])
    shared = hdr[5] > 0
    cfg = LlamaConfig(hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], abs(hdr[5]), hdr[6])
    a = np.frombuffer(raw[28:], dtype=F32)
    c, hs = cfg, cfg.head_size
    off = 0

    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        t = a[off:off + n].reshape(shape)
        off += n
        return t

    d = {}
    d["tok_emb"] = take(c.vocab_size, c.dim)
    d["rms_att"] = take(c.n_layers, c.dim)
    d["wq"] = take(c.n_layers, c.dim, c.dim)               # (out, in) like run.c matmul
    d["wk"] = take(c.n_layers, c.kv_dim, c.dim)
    d["wv"] = take(c.n_layers, c.kv_dim, c.dim)
    d["wo"] = take(c.n_layers, c.dim, c.dim)
    d["rms_ffn"] = take(c.n_layers, c.dim)
    d["w1"] = take(c.n_layers, c.hidden_dim, c.dim)
    d["w2"] = take(c.n_layers, c.dim, c.hidden_dim)
    d["w3"] = take(c.n_layers, c.hidden_dim, c.dim)
    d["rms_final"] = take(c.dim)
    take(c.seq_len * hs // 2)
    take(c.seq_len * hs // 2)
    d["wcls"] = d["tok_emb"] if shared else take(c.vocab_size, c.dim)
    return LlamaWeights(cfg, d)


def rope_freq(W, j):
    """rotary frequency of pair j within a head: explicit table (W.rope_freqs, e.g. Llama 3 scaled
    rope) or theta^(-2j/head_size) (MLA: over rope_dim). Pairs are adjacent elements (2j, 2j+1), as in llama2.c."""
    fr = getattr(W, "rope_freqs", None)
    if fr is not None:
        return F32(fr[j])
    hs = W.cfg.rope_dim if W.cfg.mla else W.cfg.head_size
    return F32(1.0) / np.power(F32(W.cfg.rope_theta), F32(2 * j) / F32(hs))


# ----------------------------------------------------------------------------- mixture of experts
# Format (.npz): everything of a dense model plus, per layer, a router `wr` (E x dim) and experts
# w1/w3 (E x hidden x dim), w2 (E x dim x hidden); optional shared experts ws1/ws2/ws3 (S x ...).
# The FFN of a token is  sum_j g_j * expert_{e_j}(x) + sum_s shared_s(x),  where e_1..e_k are the
# k largest router logits (ties: lowest index) and g = softmax over those k logits (Mixtral).

ROUTERS = ("softmax", "sigmoid")


def hf_layer_windows(cfg: dict, n_layers: int) -> tuple:
    """per-layer attention windows from a Hugging Face config (0 = full attention): `layer_types`
    (Mistral, Qwen, Gemma 3, gpt-oss), else `sliding_window_pattern` (every p-th layer full,
    Gemma 2/3), else one `sliding_window` for every layer (Mistral 7B v0.1)"""
    w = cfg.get("sliding_window") or 0
    if not w or cfg.get("use_sliding_window") is False:
        return ()
    types = cfg.get("layer_types")
    if types:
        out = tuple(int(w) if t == "sliding_attention" else 0 for t in types[:n_layers])
    elif cfg.get("sliding_window_pattern"):
        p = int(cfg["sliding_window_pattern"])
        out = tuple(0 if (l + 1) % p == 0 else int(w) for l in range(n_layers))
    else:
        out = (int(w),) * n_layers
    return out if any(out) else ()


def _stack_len(c, name):
    """number of layers a per-layer tensor is stacked over"""
    if name in ("w1", "w2", "w3", "wr", "rbias", "ws1", "ws2", "ws3") and c.n_experts:
        return c.n_layers - c.first_dense
    if name in ("dw1", "dw2", "dw3"):
        return c.first_dense
    return c.n_layers


def save_model(path: str, W: LlamaWeights, dtype=F32):
    """.npz file, or (any other path) a model directory of memory-mappable per-layer files"""
    if not path.endswith(".npz"):
        w = ModelWriter(path, dtype)
        tied = W.wcls is W.tok_emb or np.array_equal(W.wcls, W.tok_emb)
        for k, v in W.__dict__.items():
            if k == "cfg" or (k == "wcls" and tied):
                continue
            if isinstance(v, LayerStack) or (isinstance(v, np.ndarray) and v.ndim >= 2 and k not in
                                             ("tok_emb", "wcls", "rope_freqs") and len(v) == _stack_len(W.cfg, k)):
                w.stack(k, (v[i] for i in range(len(v))))
            elif isinstance(v, np.ndarray):
                w.put(k, v)
        return w.close(W.cfg, tied)
    c = W.cfg
    meta = np.array([c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len,
                     c.n_experts, c.top_k, c.n_shared, int(c.rope_theta),
                     c.q_lora, c.kv_lora, c.rope_dim, c.nope_dim, c.v_dim,
                     c.first_dense, c.moe_hidden, ROUTERS.index(c.router), int(c.norm_topk), c.n_group,
                     c.topk_group], np.int64)
    arrs = {k: v for k, v in W.__dict__.items() if isinstance(v, np.ndarray)}
    if any(c.layer_windows):
        arrs["__win__"] = np.array(c.layer_windows, np.int64)
    np.savez(path, __cfg__=meta, __cfgf__=np.array([c.rope_theta, c.attn_scale, c.route_scale], np.float64),
             **arrs)


# ----------------------------------------------------------------------------- model directories
# For models too big for memory (Kimi K2: 1T weights) a model is a directory: config.json plus one
# .npy file per tensor, and per layer for per-layer tensors (wq/00003.npy). Files are memory-mapped,
# so only the layers being worked on are read; nothing ever holds the whole model.

class LayerStack:
    """a per-layer tensor stored as one memory-mapped .npy file per layer; W.w1[l] or W.w1[l, e]"""

    def __init__(self, d: str, n: int):
        self.d, self.n = d, n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rest = ()
        if isinstance(idx, tuple):
            idx, rest = idx[0], idx[1:]
        if idx < 0:
            idx += self.n
        a = np.load(os.path.join(self.d, f"{idx:05d}.npy"), mmap_mode="r")
        return a[rest] if rest else a

    @property
    def shape(self):
        return (self.n,) + self[0].shape


class ModelWriter:
    """streams a model to a directory, tensor by tensor and layer by layer"""

    def __init__(self, path: str, dtype=F32):
        self.path, self.dtype, self.meta = path, dtype, {}
        os.makedirs(path, exist_ok=True)

    def put(self, name: str, a):
        np.save(os.path.join(self.path, name + ".npy"), np.asarray(a, self.dtype))
        self.meta[name] = 0

    def stack(self, name: str, layers):
        d = os.path.join(self.path, name)
        os.makedirs(d, exist_ok=True)
        n = 0
        for i, a in enumerate(layers):
            np.save(os.path.join(d, f"{i:05d}.npy"), np.asarray(a, self.dtype))
            n += 1
        self.meta[name] = n

    def close(self, cfg: "LlamaConfig", tied: bool):
        import dataclasses
        json.dump(dict(config=dataclasses.asdict(cfg), tied=tied, tensors=self.meta),
                  open(os.path.join(self.path, "config.json"), "w"), indent=1)
        return load_model(self.path)


def _load_dir(path: str) -> LlamaWeights:
    m = json.load(open(os.path.join(path, "config.json")))
    cfg = LlamaConfig(**m["config"])
    cfg.layer_windows = tuple(cfg.layer_windows)
    d = {}
    for name, n in m["tensors"].items():
        d[name] = LayerStack(os.path.join(path, name), n) if n else \
            np.load(os.path.join(path, name + ".npy"), mmap_mode="r")
    if m.get("tied") and "wcls" not in d:
        d["wcls"] = d["tok_emb"]
    return LlamaWeights(cfg, d)


def load_model(path: str) -> LlamaWeights:
    """llama2.c .bin, hardwire .npz (dense or mixture of experts), or a hardwire model directory"""
    if os.path.isdir(path):
        return _load_dir(path)
    if not path.endswith(".npz"):
        return load_llama2c(path)
    z = np.load(path)
    m = [int(v) for v in z["__cfg__"]]
    cfg = LlamaConfig(*m[:7], n_experts=m[7], top_k=m[8], n_shared=m[9],
                      rope_theta=float(m[10]) if len(m) > 10 else 10000.0)
    if len(m) > 15:
        cfg.q_lora, cfg.kv_lora, cfg.rope_dim, cfg.nope_dim, cfg.v_dim = m[11:16]
    if len(m) > 21:
        cfg.first_dense, cfg.moe_hidden = m[16], m[17]
        cfg.router, cfg.norm_topk, cfg.n_group, cfg.topk_group = ROUTERS[m[18]], bool(m[19]), m[20], m[21]
    if "__win__" in z.files:
        cfg.layer_windows = tuple(int(v) for v in z["__win__"])
    if "__cfgf__" in z.files:
        f = [float(v) for v in z["__cfgf__"]]
        cfg.rope_theta, cfg.attn_scale = f[:2]
        if len(f) > 2:
            cfg.route_scale = f[2]
    return LlamaWeights(cfg, {k: z[k].astype(F32) for k in z.files if not k.startswith("__")})


def upcycle(W: LlamaWeights, n_experts=8, top_k=2, noise=0.02, seed=0) -> LlamaWeights:
    """Dense -> mixture of experts: every expert starts as a perturbed copy of the FFN and the router
    is random, so the model keeps (almost) its quality. The usual starting point of MoE training."""
    rng = np.random.default_rng(seed)
    c = W.cfg
    d = {k: v for k, v in W.__dict__.items() if isinstance(v, np.ndarray)}
    for nm in ("w1", "w2", "w3"):
        base = d.pop(nm)
        d[nm] = np.stack([base * (1 + noise * rng.standard_normal(base.shape)).astype(F32)
                          for _ in range(n_experts)], axis=1).astype(F32)      # (L, E, ...)
    d["wr"] = (rng.standard_normal((c.n_layers, n_experts, c.dim)) / np.sqrt(c.dim)).astype(F32)
    cfg = LlamaConfig(c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len,
                      n_experts=n_experts, top_k=top_k, rope_theta=c.rope_theta)
    return LlamaWeights(cfg, d)


def route_select(c: LlamaConfig, rl, bias):
    """experts chosen for router logits rl and their gates (float), as Hugging Face computes them.
    softmax (Mixtral): top-k logits, softmax over them. sigmoid (DeepSeek-V3, Kimi K2): s = sigmoid(rl),
    choice = s + bias; with groups, only the topk_group groups with the largest sum of their two best
    choices compete; top-k by choice; gates s[sel] (/ their sum if norm_topk) * route_scale."""
    if c.router == "softmax":
        sel = topk_stable(rl, c.top_k)
        g = np.exp(rl[sel] - rl[sel].max())
        return sel, (g / g.sum()).astype(F32)
    s = 1.0 / (1.0 + np.exp(-rl.astype(np.float64)))
    ch = s + bias
    if c.n_group > 1:
        gs = ch.reshape(c.n_group, -1)
        gsc = np.sort(gs, axis=1)[:, -2:].sum(1)
        keep = topk_stable(gsc, c.topk_group)
        mask = np.zeros(c.n_group, bool)
        mask[keep] = True
        ch = np.where(np.repeat(mask, len(rl) // c.n_group), ch, -np.inf)
    sel = topk_stable(ch, c.top_k)
    g = s[sel]
    if c.norm_topk:
        g = g / (g.sum() + 1e-20)
    return sel, (g * c.route_scale).astype(F32)


def topk_stable(v, k):
    """indices of the k largest values, ties broken by the lowest index (as the chip does)"""
    sel = []
    for _ in range(k):
        best = None
        for e in range(len(v)):
            if e not in sel and (best is None or v[e] > v[best]):
                best = e
        sel.append(best)
    return sel


# ----------------------------------------------------------------------------- tokenizer

class Tokenizer:
    """llama2.c tokenizer.bin (sentencepiece BPE export). A side file <name>.json written by the
    Hugging Face converter gives the start (bos) and end (eos) token ids; llama2.c models use 1 for both
    (a story ends when the model emits the start token, as in run.c)."""

    def __init__(self, path: str, vocab_size: int):
        import json
        import os
        side = os.path.splitext(path)[0] + ".json"
        info = json.load(open(side)) if os.path.exists(side) else {}
        eos = info.get("eos_id")
        self.bos = int(info["bos_id"]) if info.get("bos_id") is not None else 1
        self.eos = int(eos[0] if isinstance(eos, list) else eos) if eos is not None else 1
        raw = open(path, "rb").read()
        self.max_len = struct.unpack("i", raw[:4])[0]
        off = 4
        self.vocab: List[bytes] = []
        self.scores: List[float] = []
        for _ in range(vocab_size):
            s, n = struct.unpack("fi", raw[off:off + 8])
            off += 8
            self.vocab.append(raw[off:off + n])
            off += n
            self.scores.append(s)
        self.lookup = {t: i for i, t in enumerate(self.vocab)}

    def decode_piece(self, prev: int, tok: int) -> bytes:
        p = self.vocab[tok]
        if prev == self.bos and p.startswith(b" "):
            p = p[1:]
        if p.startswith(b"<0x") and p.endswith(b">") and len(p) == 6:
            return bytes([int(p[3:5], 16)])
        return p

    def decode(self, toks: List[int]) -> str:
        out, prev = b"", self.bos
        for t in toks:
            out += self.decode_piece(prev, t)
            prev = t
        return out.decode("utf-8", errors="replace")

    def encode(self, text: str, bos=True) -> List[int]:
        toks = [self.bos] if bos else []
        if text and b" " in self.lookup:
            toks.append(self.lookup[b" "])            # dummy prefix, as run.c
        byte_fallback = all(self.vocab[b + 3] == f"<0x{b:02X}>".encode() for b in (0, 255)) \
            if len(self.vocab) > 258 else False
        for chu in text:                              # whole UTF-8 character first, then its bytes (run.c)
            cb = chu.encode("utf-8")
            if cb in self.lookup:
                toks.append(self.lookup[cb])
                continue
            for ch in cb:
                b = bytes([ch])
                if b in self.lookup:
                    toks.append(self.lookup[b])
                elif byte_fallback:
                    toks.append(ch + 3)
                else:
                    raise ValueError(f"character {chu!r} cannot be encoded with this vocabulary")
        while True:
            best, bi = -1e10, -1
            for i in range(len(toks) - 1):
                m = self.vocab[toks[i]] + self.vocab[toks[i + 1]]
                j = self.lookup.get(m)
                if j is not None and self.scores[j] > best:
                    best, bi = self.scores[j], j
                    pos = i
            if bi < 0:
                break
            toks[pos:pos + 2] = [bi]
        return toks


# ----------------------------------------------------------------------------- float reference

def rmsnorm(x, w):
    ss = F32(np.sum(x * x, dtype=F32) / F32(len(x)) + F32(1e-5))
    return (w * (x * F32(1.0 / np.sqrt(ss)))).astype(F32)


class FloatLlama:
    def __init__(self, W: LlamaWeights):
        self.W, self.c = W, W.cfg
        c = self.c
        if c.mla:   # cache: normalized KV latent + rotary key, per position
            self.kc = np.zeros((c.n_layers, c.seq_len, c.kv_lora + c.rope_dim), F32)
        else:
            self.kc = np.zeros((c.n_layers, c.seq_len, c.kv_dim), F32)
            self.vc = np.zeros((c.n_layers, c.seq_len, c.kv_dim), F32)
        self.trace = None

    def forward(self, tok: int, pos: int) -> np.ndarray:
        W, c = self.W, self.c
        hs = c.head_size
        x = W.tok_emb[tok].copy()
        tr = self.trace
        for l in range(c.n_layers):
            xb = rmsnorm(x, W.rms_att[l])
            if c.mla:
                x = x + self._mla(l, xb, pos, tr)
                xb = rmsnorm(x, W.rms_ffn[l])
                if c.is_moe(l):
                    x = self._moe(l, x, xb, tr)
                else:
                    if tr is not None:
                        tr.setdefault(f"L{l}.xb2", []).append(xb.copy())
                    x = x + self._ffn(l, xb, *W.dense_ffn(l), tr)
                continue
            q = W.wq[l] @ xb
            k = W.wk[l] @ xb
            v = W.wv[l] @ xb
            for i in range(0, c.dim, 2):
                hd = i % hs
                f = rope_freq(W, hd // 2)
                val = F32(pos) * f
                fc, fs = F32(np.cos(val)), F32(np.sin(val))
                for vec in ((q, k) if i < c.kv_dim else (q,)):
                    v0, v1 = vec[i], vec[i + 1]
                    vec[i] = v0 * fc - v1 * fs
                    vec[i + 1] = v0 * fs + v1 * fc
            self.kc[l, pos] = k
            self.vc[l, pos] = v
            att_out = np.zeros(c.dim, F32)
            for h in range(c.n_heads):
                qh = q[h * hs:(h + 1) * hs]
                kvh = (h // c.kv_mul) * hs
                lo = c.attn_lo(l, pos)
                K = self.kc[l, lo:pos + 1, kvh:kvh + hs]
                sc = (K @ qh) / F32(np.sqrt(F32(hs)))
                sc = np.exp(sc - sc.max())
                sc = sc / sc.sum()
                att_out[h * hs:(h + 1) * hs] = sc @ self.vc[l, lo:pos + 1, kvh:kvh + hs]
            if tr is not None:
                tr.setdefault(f"L{l}.xb", []).append(xb.copy())
                tr.setdefault(f"L{l}.q", []).append(q.copy())
                tr.setdefault(f"L{l}.k", []).append(k.copy())
                tr.setdefault(f"L{l}.v", []).append(v.copy())
                tr.setdefault(f"L{l}.att", []).append(att_out.copy())
            x = x + W.wo[l] @ att_out
            xb = rmsnorm(x, W.rms_ffn[l])
            if c.is_moe(l):
                x = self._moe(l, x, xb, tr)
                continue
            w1, w2, w3 = W.dense_ffn(l)
            h1 = w1 @ xb
            h3 = w3 @ xb
            hb = (h1 * (F32(1.0) / (F32(1.0) + np.exp(-h1)))) * h3
            if tr is not None:
                tr.setdefault(f"L{l}.x_mid", []).append(x.copy())
                tr.setdefault(f"L{l}.xb2", []).append(xb.copy())
                tr.setdefault(f"L{l}.h1", []).append(h1.copy())
                tr.setdefault(f"L{l}.h3", []).append(h3.copy())
                tr.setdefault(f"L{l}.hb", []).append(hb.copy())
            x = x + w2 @ hb
            if tr is not None:
                tr.setdefault(f"L{l}.x_out", []).append(x.copy())
        x = rmsnorm(x, W.rms_final)
        if tr is not None:
            tr.setdefault("final", []).append(x.copy())
        return (W.wcls @ x).astype(F32)


    def _rope(self, v, pos):
        """rotate adjacent pairs of a rotary segment (MLA: rope_dim values)"""
        v = v.copy()
        for j in range(len(v) // 2):
            val = F32(pos) * rope_freq(self.W, j)
            fc, fs = F32(np.cos(val)), F32(np.sin(val))
            v0, v1 = v[2 * j], v[2 * j + 1]
            v[2 * j] = v0 * fc - v1 * fs
            v[2 * j + 1] = v0 * fs + v1 * fc
        return v

    def _mla(self, l, xb, pos, tr):
        """multi-head latent attention (DeepSeek-V2/V3), computed in the absorbed form the chip uses:
        the cache holds c_kv = norm(W_dkv x) and the rotary key k_pe; head h scores
        (W_uk_h^T q_nope_h) . c_kv + q_pe_h . k_pe and outputs W_uv_h (softmax @ c_kv).
        Equal to the textbook form (k_nope_h = W_uk_h c_kv, v_h = W_uv_h c_kv) in exact arithmetic."""
        W, c = self.W, self.c
        H, nd, rd, vd, C = c.n_heads, c.nope_dim, c.rope_dim, c.v_dim, c.kv_lora
        t = {}
        if c.q_lora:
            t["cq"] = W.wqa[l] @ xb
            t["cqn"] = src = rmsnorm(t["cq"], W.q_norm[l])
        else:
            src = xb
        q = (W.wqb[l] @ src).reshape(H, nd + rd)
        kva = W.wkva[l] @ xb
        t["kvc"] = kva[:C].copy()
        ckv = rmsnorm(kva[:C], W.kv_norm[l])
        kpe = self._rope(kva[C:], pos)
        self.kc[l, pos, :C], self.kc[l, pos, C:] = ckv, kpe
        wkvb = W.wkvb[l].reshape(H, nd + vd, C)
        K = self.kc[l, c.attn_lo(l, pos):pos + 1]
        qc, qpe, vo = np.zeros((H, C), F32), np.zeros((H, rd), F32), np.zeros((H, vd), F32)
        for h in range(H):
            qc[h] = wkvb[h, :nd].T @ q[h, :nd]
            qpe[h] = self._rope(q[h, nd:], pos)
            sc = (K[:, :C] @ qc[h] + K[:, C:] @ qpe[h]) * F32(c.mla_scale)
            sc = np.exp(sc - sc.max())
            sc = sc / sc.sum()
            vo[h] = wkvb[h, nd:] @ (sc @ K[:, :C])
        if tr is not None:
            t.update(xb=xb, qn=q[:, :nd].reshape(-1), qc=qc.reshape(-1), qpe=qpe.reshape(-1), ckv=ckv, kpe=kpe,
                     vo=vo.reshape(-1))
            for k_, v_ in t.items():
                tr.setdefault(f"L{l}.{k_}", []).append(np.array(v_, F32).copy())
        return (W.wo[l] @ vo.reshape(-1)).astype(F32)

    def _ffn(self, l, xb, w1, w2, w3, tr):
        h1 = w1 @ xb
        h3 = w3 @ xb
        hb = (h1 * (F32(1.0) / (F32(1.0) + np.exp(-h1)))) * h3
        if tr is not None:
            tr.setdefault(f"L{l}.h1", []).append(h1.copy())
            tr.setdefault(f"L{l}.h3", []).append(h3.copy())
            tr.setdefault(f"L{l}.hb", []).append(hb.copy())
        return w2 @ hb

    def _moe(self, l, x, xb, tr):
        W, c = self.W, self.c
        if tr is not None:
            tr.setdefault(f"L{l}.xb2", []).append(xb.copy())
        for s_ in range(c.n_shared):
            x = x + self._ffn(l, xb, *W.shared_expert(l, s_), tr)
        rl = W.router_w(l) @ xb
        if tr is not None:
            tr.setdefault(f"L{l}.rl", []).append(rl.copy())
        sel, g = route_select(c, rl, W.router_bias(l))
        for j, e in enumerate(sel):
            x = x + F32(g[j]) * self._ffn(l, xb, *W.expert(l, e), tr)
        if tr is not None:
            tr.setdefault(f"L{l}.x_out", []).append(x.copy())
        return x.astype(F32)


def generate(model, prompt_toks: List[int], steps: int, stop: int = 1) -> List[int]:
    """Greedy generation exactly like run.c (-t 0): stops at token `stop` (llama2.c: BOS = 1)."""
    toks = list(prompt_toks)
    tok, out = toks[0], []
    for pos in range(steps):
        logits = model.forward(tok, pos)
        if pos < len(toks) - 1:
            nxt = toks[pos + 1]
        else:
            nxt = int(np.argmax(logits))
        if nxt == stop:
            break
        out.append(nxt)
        tok = nxt
    return out


def main(argv=None):
    """python -m hardwire.llm.model upcycle MODEL.bin OUT.npz --experts 8 --top-k 2"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m hardwire.llm.model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("upcycle", help="turn a dense model into a mixture of experts (experts = copies of the FFN)")
    u.add_argument("model")
    u.add_argument("out")
    u.add_argument("--experts", type=int, default=8)
    u.add_argument("--top-k", type=int, default=2)
    u.add_argument("--noise", type=float, default=0.02, help="relative perturbation of each expert copy")
    u.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    W = upcycle(load_model(a.model), a.experts, a.top_k, a.noise, a.seed)
    save_model(a.out, W)
    print(f"{a.out}: {W.n_params():,} parameters, {a.experts} experts, top-{a.top_k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
