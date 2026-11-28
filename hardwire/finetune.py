"""Quantization-aware fine-tuning (straight-through estimator) on the lowered
dense chain.  Lets very cheap settings (ternary / 3-bit weights) keep the
accuracy that plain rounding destroys.  Needs labelled training data.

The fake-quantizer mirrors quantize.py exactly (scale = max|w| / qmax per
neuron, one shared scale for the output layer), so the fine-tuned weights
land on the grid the hardware uses.  Structural zeros (e.g. from lowered
convolutions) stay zero.
"""
from __future__ import annotations

import copy

import numpy as np

from .ir import FloatModel


def _fq(W, qmax, shared):
    amax = np.abs(W).max() if shared else np.abs(W).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / qmax, 1.0)
    return np.clip(np.round(W / s), -qmax, qmax) * s


def finetune(fm: FloatModel, X, Y, wbits: int, epochs: int = 30, lr: float = 1e-3, batch: int = 64,
             seed: int = 0, verbose=True) -> FloatModel:
    fm = copy.deepcopy(fm)
    X = np.asarray(X, np.float64).reshape(len(X), -1)
    Y = np.asarray(Y).astype(int).reshape(-1)
    n_cls = fm.n_out
    qmax = (1 << (wbits - 1)) - 1
    rng = np.random.default_rng(seed)
    Ls = fm.layers
    masks = [L.W != 0 for L in Ls]
    m = [[np.zeros_like(L.W), np.zeros_like(L.b)] for L in Ls]
    v = [[np.zeros_like(L.W), np.zeros_like(L.b)] for L in Ls]
    t = 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    onehot = np.eye(n_cls)
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            bi = idx[s:s + batch]
            acts, pre = [X[bi]], []
            Wq = [_fq(L.W, qmax, i == len(Ls) - 1) for i, L in enumerate(Ls)]
            for i, L in enumerate(Ls):
                z = acts[-1] @ Wq[i].T + L.b
                pre.append(z)
                acts.append(np.maximum(z, 0) if L.relu else z)
            z = acts[-1]
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            g = (p - onehot[Y[bi]]) / len(bi)
            t += 1
            for i in reversed(range(len(Ls))):
                if Ls[i].relu:
                    g = g * (pre[i] > 0)
                gW = (g.T @ acts[i]) * masks[i]          # STE: gradient passes the quantizer
                gb = g.sum(0)
                if i > 0:
                    g = g @ Wq[i]
                for k, (P, G) in enumerate(((Ls[i].W, gW), (Ls[i].b, gb))):
                    m[i][k] = b1 * m[i][k] + (1 - b1) * G
                    v[i][k] = b2 * v[i][k] + (1 - b2) * G * G
                    upd = lr * (m[i][k] / (1 - b1 ** t)) / (np.sqrt(v[i][k] / (1 - b2 ** t)) + eps)
                    P -= upd
            for i, L in enumerate(Ls):
                L.W *= masks[i]
        if verbose and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1):
            print(f"[hardwire] finetune w{wbits} epoch {ep + 1}/{epochs} "
                  f"train acc {np.mean(_pred(Ls, X, qmax) == Y):.3f}", flush=True)
    return fm


def _pred(Ls, X, qmax):
    a = X
    for i, L in enumerate(Ls):
        a = a @ _fq(L.W, qmax, i == len(Ls) - 1).T + L.b
        if L.relu:
            a = np.maximum(a, 0)
    return np.argmax(a, 1)
