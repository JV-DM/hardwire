"""Quantization-aware training of a llama2.c model to low-bit (e.g. ternary) weights.

Self-distillation: the original float model is the teacher; the student, with
fake-quantized weights (straight-through estimator), learns to match the
teacher's next-token distribution on text the teacher itself generated.
No external dataset is needed.

Weight quantizer (must match intmodel.qrow with qmax = 2^(bits-1)-1):
    s_row = max|W_row| / qmax,   W_q = clip(round(W / s_row), -qmax, qmax) * s_row
For ternary training the scale is absmean-based (BitNet b1.58 style); after
training the weights are snapped to {-s, 0, +s} per row, so the max-based
integer quantizer reproduces them exactly.

    python -m hardwire.llm.qat model.bin corpus_ids.txt out.bin --bits 2 --steps 3000
"""
from __future__ import annotations

import argparse
import struct
import time

import numpy as np

MATS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


def build(cfg):
    import jax
    import jax.numpy as jnp

    hs = cfg.head_size
    T_MAX = cfg.seq_len
    j = np.arange(hs // 2)
    freq = 1.0 / np.power(10000.0, 2 * j / hs)
    ang = np.arange(T_MAX)[:, None] * freq[None, :]
    COS, SIN = jnp.asarray(np.cos(ang), jnp.float32), jnp.asarray(np.sin(ang), jnp.float32)

    def fq_ternary(W):
        # absmean scale per row; STE
        s = jnp.mean(jnp.abs(W), axis=-1, keepdims=True) + 1e-8
        q = jnp.clip(jnp.round(W / s), -1, 1) * s
        return W + jax.lax.stop_gradient(q - W)

    def fq_int(W, qmax):
        s = jnp.max(jnp.abs(W), axis=-1, keepdims=True) / qmax + 1e-12
        q = jnp.clip(jnp.round(W / s), -qmax, qmax) * s
        return W + jax.lax.stop_gradient(q - W)

    def rms(x, g):
        return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-5) * g

    def rope(v, T):
        # v: (B, T, H, hs) ; pairs (2i, 2i+1)
        a, b = v[..., 0::2], v[..., 1::2]
        c, s = COS[:T][None, :, None, :], SIN[:T][None, :, None, :]
        return jnp.stack([a * c - b * s, a * s + b * c], -1).reshape(v.shape)

    def forward(p, toks, bits):
        B, T = toks.shape
        quant = (lambda W: W) if bits is None else (fq_ternary if bits == 2 else (lambda W: fq_int(W, (1 << (bits - 1)) - 1)))
        emb = p["tok_emb"] if bits is None else fq_int(p["tok_emb"], 127)
        x = emb[toks]
        mask = jnp.tril(jnp.ones((T, T), bool))
        for l in range(cfg.n_layers):
            W = {k: quant(p[k][l]) for k in MATS}
            xb = rms(x, p["rms_att"][l])
            q = (xb @ W["wq"].T).reshape(B, T, cfg.n_heads, hs)
            k = (xb @ W["wk"].T).reshape(B, T, cfg.n_kv_heads, hs)
            v = (xb @ W["wv"].T).reshape(B, T, cfg.n_kv_heads, hs)
            q, k = rope(q, T), rope(k, T)
            k = jnp.repeat(k, cfg.kv_mul, axis=2)
            v = jnp.repeat(v, cfg.kv_mul, axis=2)
            att = jnp.einsum("bthd,bshd->bhts", q, k) / np.sqrt(hs)
            att = jnp.where(mask[None, None], att, -1e30)
            att = jax.nn.softmax(att, -1)
            o = jnp.einsum("bhts,bshd->bthd", att, v).reshape(B, T, cfg.dim)
            x = x + o @ W["wo"].T
            xb = rms(x, p["rms_ffn"][l])
            h = jax.nn.silu(xb @ W["w1"].T) * (xb @ W["w3"].T)
            x = x + h @ W["w2"].T
        x = rms(x, p["rms_final"])
        return x @ emb.T

    return forward


def train(model_bin, corpus, out_bin, bits=2, steps=3000, batch=16, seq=256, lr=2e-3, seed=0, log=print):
    import jax
    import jax.numpy as jnp

    from .model import load_llama2c
    Wt = load_llama2c(model_bin)
    cfg = Wt.cfg
    forward = build(cfg)
    names = ["tok_emb", "rms_att", "rms_ffn", "rms_final"] + list(MATS)
    teacher = {k: jnp.asarray(getattr(Wt, k)) for k in names}
    params = {k: jnp.asarray(getattr(Wt, k)) for k in names}
    seqs = [np.array(s[:seq + 1]) for s in corpus if len(s) > 8]
    rng = np.random.default_rng(seed)

    def batch_of():
        idx = rng.integers(0, len(seqs), batch)
        out = np.zeros((batch, seq), np.int32)
        msk = np.zeros((batch, seq), np.float32)
        for b, i in enumerate(idx):
            s = seqs[i][:seq]
            out[b, :len(s)] = s
            msk[b, :len(s)] = 1
        return jnp.asarray(out), jnp.asarray(msk)

    def loss_fn(p, toks, msk):
        tl = jax.lax.stop_gradient(forward(teacher, toks, None))
        sl = forward(p, toks, bits)
        tp = jax.nn.log_softmax(tl, -1)
        sp = jax.nn.log_softmax(sl, -1)
        kl = jnp.sum(jnp.exp(tp) * (tp - sp), -1)
        agree = (jnp.argmax(tl, -1) == jnp.argmax(sl, -1)).astype(jnp.float32)
        return jnp.sum(kl * msk) / jnp.sum(msk), jnp.sum(agree * msk) / jnp.sum(msk)

    # Adam with cosine decay; norms (gains) are trained too
    m = {k: jnp.zeros_like(v) for k, v in params.items()}
    v = {k: jnp.zeros_like(v) for k, v in params.items()}

    @jax.jit
    def step(p, m, v, t, toks, msk):
        (l, ag), g = jax.value_and_grad(loss_fn, has_aux=True)(p, toks, msk)
        lr_t = lr * 0.5 * (1 + jnp.cos(jnp.pi * jnp.minimum(t / steps, 1.0)))
        newp, newm, newv = {}, {}, {}
        for k in p:
            newm[k] = 0.9 * m[k] + 0.1 * g[k]
            newv[k] = 0.999 * v[k] + 0.001 * g[k] * g[k]
            mh = newm[k] / (1 - 0.9 ** t)
            vh = newv[k] / (1 - 0.999 ** t)
            newp[k] = p[k] - lr_t * mh / (jnp.sqrt(vh) + 1e-8)
        return newp, newm, newv, l, ag

    t0 = time.time()
    hist = []
    for t in range(1, steps + 1):
        toks, msk = batch_of()
        params, m, v, l, ag = step(params, m, v, jnp.float32(t), toks, msk)
        hist.append((float(l), float(ag)))
        if t % max(1, steps // 30) == 0 or t == 1:
            L = np.mean([h[0] for h in hist[-50:]])
            A = np.mean([h[1] for h in hist[-50:]])
            log(f"[qat] step {t}/{steps}  KL {L:.4f}  top-1 agreement {A:.4f}  ({time.time() - t0:.0f}s)")
    # snap to the integer grid and export in llama2.c format
    P = {k: np.asarray(params[k], np.float32) for k in names}
    for k in MATS:
        Wl = P[k]
        if bits == 2:
            s = np.mean(np.abs(Wl), axis=-1, keepdims=True) + 1e-8
            P[k] = (np.clip(np.round(Wl / s), -1, 1) * s).astype(np.float32)
        else:
            qm = (1 << (bits - 1)) - 1
            s = np.max(np.abs(Wl), axis=-1, keepdims=True) / qm + 1e-12
            P[k] = (np.clip(np.round(Wl / s), -qm, qm) * s).astype(np.float32)
    write_llama2c(out_bin, cfg, P)
    return P, hist


def write_llama2c(path, cfg, P):
    c = cfg
    with open(path, "wb") as f:
        f.write(struct.pack("7i", c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len))
        for k in ("tok_emb", "rms_att", "wq", "wk", "wv", "wo", "rms_ffn", "w1", "w2", "w3", "rms_final"):
            f.write(np.asarray(P[k], np.float32).tobytes())
        hs = c.head_size
        f.write(np.zeros(c.seq_len * hs // 2 * 2, np.float32).tobytes())   # legacy freq_cis slots


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("corpus", help="text file: one story per line, space-separated token ids (BOS added)")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args(argv)
    corpus = [[1] + [int(t) for t in l.split()] for l in open(a.corpus) if l.strip()]
    train(a.model, corpus, a.out, a.bits, a.steps, a.batch, lr=a.lr)


if __name__ == "__main__":
    main()
