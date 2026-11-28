"""Llama-architecture models in llama2.c format: loader, tokenizer, float reference.

The float forward pass follows llama2.c's run.c operation by operation
(float32), so greedy generation reproduces run.c's output.
"""
from __future__ import annotations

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

    def n_params(self):
        c = self.cfg
        return (c.vocab_size * c.dim + c.n_layers * (2 * c.dim + 2 * c.dim * c.dim + 2 * c.dim * c.kv_dim
                                                      + 3 * c.dim * c.hidden_dim) + c.dim)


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


# ----------------------------------------------------------------------------- tokenizer

class Tokenizer:
    """llama2.c tokenizer.bin (sentencepiece BPE export)."""

    def __init__(self, path: str, vocab_size: int):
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
        if prev == 1 and p.startswith(b" "):
            p = p[1:]
        if p.startswith(b"<0x") and p.endswith(b">") and len(p) == 6:
            return bytes([int(p[3:5], 16)])
        return p

    def decode(self, toks: List[int]) -> str:
        out, prev = b"", 1
        for t in toks:
            out += self.decode_piece(prev, t)
            prev = t
        return out.decode("utf-8", errors="replace")

    def encode(self, text: str, bos=True) -> List[int]:
        toks = [1] if bos else []
        if text:
            toks.append(self.lookup[b" "])            # dummy prefix, as run.c
        for ch in text.encode("utf-8"):
            b = bytes([ch])
            toks.append(self.lookup[b] if b in self.lookup else ch + 3)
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
            q = W.wq[l] @ xb
            k = W.wk[l] @ xb
            v = W.wv[l] @ xb
            for i in range(0, c.dim, 2):
                hd = i % hs
                f = F32(1.0) / np.power(F32(10000.0), F32(hd) / F32(hs))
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
                K = self.kc[l, :pos + 1, kvh:kvh + hs]
                sc = (K @ qh) / F32(np.sqrt(F32(hs)))
                sc = np.exp(sc - sc.max())
                sc = sc / sc.sum()
                att_out[h * hs:(h + 1) * hs] = sc @ self.vc[l, :pos + 1, kvh:kvh + hs]
            if tr is not None:
                tr.setdefault(f"L{l}.xb", []).append(xb.copy())
                tr.setdefault(f"L{l}.q", []).append(q.copy())
                tr.setdefault(f"L{l}.k", []).append(k.copy())
                tr.setdefault(f"L{l}.v", []).append(v.copy())
                tr.setdefault(f"L{l}.att", []).append(att_out.copy())
            x = x + W.wo[l] @ att_out
            xb = rmsnorm(x, W.rms_ffn[l])
            h1 = W.w1[l] @ xb
            h3 = W.w3[l] @ xb
            hb = (h1 * (F32(1.0) / (F32(1.0) + np.exp(-h1)))) * h3
            if tr is not None:
                tr.setdefault(f"L{l}.x_mid", []).append(x.copy())
                tr.setdefault(f"L{l}.xb2", []).append(xb.copy())
                tr.setdefault(f"L{l}.h1", []).append(h1.copy())
                tr.setdefault(f"L{l}.h3", []).append(h3.copy())
                tr.setdefault(f"L{l}.hb", []).append(hb.copy())
            x = x + W.w2[l] @ hb
            if tr is not None:
                tr.setdefault(f"L{l}.x_out", []).append(x.copy())
        x = rmsnorm(x, W.rms_final)
        if tr is not None:
            tr.setdefault("final", []).append(x.copy())
        return (W.wcls @ x).astype(F32)


def generate(model, prompt_toks: List[int], steps: int) -> List[int]:
    """Greedy generation exactly like run.c (-t 0): stops at BOS (token 1)."""
    toks = list(prompt_toks)
    tok, out = toks[0], []
    for pos in range(steps):
        logits = model.forward(tok, pos)
        if pos < len(toks) - 1:
            nxt = toks[pos + 1]
        else:
            nxt = int(np.argmax(logits))
        if nxt == 1:
            break
        out.append(nxt)
        tok = nxt
    return out
