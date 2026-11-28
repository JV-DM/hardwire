"""Integer quantization and the bit-exact golden model.

Arithmetic contract (identical in Python and in the generated Verilog):

  activations : signed int8 (ReLU layers clamp to [0, 127])
  weights     : signed `wbits`-bit integers, one scale per output neuron
                (per-neuron scales are free in hardwired silicon)
  accumulator : acc_j = b_j + sum_i w_ji * x_i            (exact, wide)
  requantize  : y_j = clamp((acc_j * M_j + 2^(s_j-1)) >> s_j, lo, 127)
                with an arithmetic (floor) shift; M_j, s_j are constants
  last layer  : logits = acc (no requantization), class = first argmax
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .ir import FloatModel

ACT_BITS = 8
ACT_MIN, ACT_MAX = -128, 127


def bits_signed(lo: int, hi: int) -> int:
    """Smallest two's-complement width holding every integer in [lo, hi]."""
    n = 1
    while not (-(1 << (n - 1)) <= lo and hi <= (1 << (n - 1)) - 1):
        n += 1
    return n


@dataclass
class QLayer:
    W: np.ndarray          # int64 (out, in)
    b: np.ndarray          # int64 (out,)
    M: np.ndarray          # int64 (out,)   requant multiplier (unused on last layer)
    S: np.ndarray          # int64 (out,)   requant shift
    relu: bool
    last: bool
    acc_lo: int = 0        # exact accumulator range over all int8 inputs
    acc_hi: int = 0

    @property
    def n_in(self):
        return self.W.shape[1]

    @property
    def n_out(self):
        return self.W.shape[0]

    @property
    def acc_bits(self):
        return bits_signed(self.acc_lo, self.acc_hi)

    @property
    def nnz(self):
        return int(np.count_nonzero(self.W))


@dataclass
class QModel:
    layers: List[QLayer]
    input_scale: float                 # x_float ≈ input_scale * x_int8
    input_shape: tuple
    wbits: int
    mbits: int
    info: dict = field(default_factory=dict)

    @property
    def n_in(self):
        return self.layers[0].n_in

    @property
    def n_out(self):
        return self.layers[-1].n_out

    @property
    def logit_bits(self):
        return self.layers[-1].acc_bits

    # ---- golden model ------------------------------------------------------
    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        return np.clip(np.round(x / self.input_scale), ACT_MIN, ACT_MAX).astype(np.int64)

    def forward_int(self, xq: np.ndarray, return_all=False):
        """Bit-exact integer inference. xq: (batch, n_in) int8 values."""
        a = np.asarray(xq, np.int64)
        assert a.min() >= ACT_MIN and a.max() <= ACT_MAX
        acts = [a]
        for L in self.layers:
            acc = a @ L.W.T + L.b
            if L.last:
                a = acc
            else:
                r = np.where(L.S > 0, np.left_shift(1, np.maximum(L.S - 1, 0)), 0)
                y = (acc * L.M + r) >> L.S
                a = np.clip(y, 0 if L.relu else ACT_MIN, ACT_MAX)
            acts.append(a)
        cls = np.argmax(a, axis=1)
        return (a, cls, acts) if return_all else (a, cls)

    def predict(self, x_float):
        return self.forward_int(self.quantize_input(x_float))[1]

    def summary(self) -> str:
        lines = [f"QModel: int8 activations, {self.wbits}-bit weights, input scale {self.input_scale:.6g}"]
        tot = 0
        for i, L in enumerate(self.layers):
            tot += L.nnz
            lines.append(f"  L{i}: {L.n_in}->{L.n_out}{' relu' if L.relu else ''}"
                         f"{' (logits)' if L.last else ''}  nnz={L.nnz}/{L.W.size}"
                         f"  acc={L.acc_bits}b")
        lines.append(f"  total nonzero weights: {tot}")
        return "\n".join(lines)

    def save(self, path):
        np.savez(path, input_scale=self.input_scale, wbits=self.wbits, mbits=self.mbits,
                 input_shape=np.array(self.input_shape), n_layers=len(self.layers),
                 **{f"{k}{i}": getattr(L, k) for i, L in enumerate(self.layers)
                    for k in ("W", "b", "M", "S")},
                 relu=np.array([L.relu for L in self.layers]))


def _requant_consts(m: float, mbits: int):
    """Integer M, shift S with M / 2^S ≈ m and M < 2^(mbits-1)."""
    if m <= 0:
        return 0, 0
    lim = (1 << (mbits - 1)) - 1
    s = int(np.floor(np.log2(lim / m)))
    s = max(0, min(s, 62))
    M = int(round(m * (1 << s)))
    while M > lim and s > 0:
        s -= 1
        M = int(round(m * (1 << s)))
    return M, s


def quantize(model: FloatModel, calib: Optional[np.ndarray] = None, wbits: int = 4,
             mbits: int = 12, prune: float = 0.0, percentile: float = 99.99,
             input_scale: Optional[float] = None, requant: str = "mult") -> QModel:
    """Post-training quantization.

    calib       : representative float inputs (batch, ...) used to choose scales
    wbits       : weight bits (2 = ternary {-1,0,+1}, 4, 8, ...)
    prune       : fraction of smallest-magnitude weights per layer forced to zero
    requant     : "mult"  - per-neuron multiplier M and shift S (most accurate)
                  "shift" - per-neuron weight scales are chosen so that requantization
                            is a pure power-of-two shift: no multipliers at all
    """
    if calib is None:
        rng = np.random.default_rng(0)
        calib = rng.uniform(-1, 1, size=(512, model.n_in))
    calib = np.asarray(calib, np.float64).reshape(len(calib), -1)
    _, fouts = model.forward(calib, return_all=True)

    def act_scale(v):
        mx = float(np.percentile(np.abs(v), percentile)) if v.size else 0.0
        return max(mx, 1e-12) / ACT_MAX

    s_x = input_scale if input_scale else act_scale(calib)
    s_in = s_x
    qmax = (1 << (wbits - 1)) - 1
    layers = []
    n = len(model.layers)
    for li, L in enumerate(model.layers):
        W = L.W.copy()
        if prune > 0:
            thr = np.quantile(np.abs(W[W != 0]), prune) if np.any(W) else 0
            W[np.abs(W) < thr] = 0.0
        last = li == n - 1
        amax = np.abs(W).max(axis=1)
        if last:
            # one shared scale so the logits stay comparable for the argmax
            amax = np.full_like(amax, amax.max())
        s_out = None if last else act_scale(fouts[li])
        if requant == "shift" and not last:
            # s_in*s_w/s_out = 2^-S exactly, with s_w >= amax/qmax so no weight clips
            ratio = np.where(amax > 0, s_out * qmax / (s_in * np.maximum(amax, 1e-300)), 1.0)
            S = np.floor(np.log2(ratio)).astype(np.int64)
            s_w = s_out * np.power(2.0, -S.astype(np.float64)) / s_in
            M = np.where(S < 0, np.left_shift(1, np.maximum(-S, 0)), 1).astype(np.int64)
            S = np.maximum(S, 0)
        else:
            s_w = np.where(amax > 0, amax / qmax, 1.0)
        Wq = np.clip(np.round(W / s_w[:, None]), -qmax, qmax).astype(np.int64)
        bq = np.round(L.b / (s_in * s_w)).astype(np.int64)
        if last:
            M = np.zeros(L.n_out, np.int64)
            S = np.zeros(L.n_out, np.int64)
        elif requant != "shift":
            ms = [_requant_consts(s_in * s_w[j] / s_out, mbits) for j in range(L.n_out)]
            M = np.array([m for m, _ in ms], np.int64)
            S = np.array([s for _, s in ms], np.int64)
        lo_in = 0 if (li > 0 and model.layers[li - 1].relu) else ACT_MIN
        pos = np.clip(Wq, 0, None).sum(1)
        neg = np.clip(Wq, None, 0).sum(1)
        # exact accumulator bounds for inputs in [lo_in, 127]
        hi = bq + pos * ACT_MAX + neg * lo_in
        lo = bq + pos * lo_in + neg * ACT_MAX
        layers.append(QLayer(Wq, bq, M, S, L.relu, last, int(lo.min()), int(hi.max())))
        if not last:
            s_in = s_out
    q = QModel(layers, s_x, model.input_shape, wbits, mbits)
    q.info = {"source": model.source, "prune": prune, "percentile": percentile, "requant": requant}
    return q


def evaluate(fm: FloatModel, qm: QModel, x, y=None) -> dict:
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    fp = np.argmax(fm.forward(x), axis=1)
    qp = qm.predict(x)
    r = {"n": int(len(x)), "agreement_float_vs_int": float(np.mean(fp == qp))}
    if y is not None:
        y = np.asarray(y).reshape(-1)
        r["float_accuracy"] = float(np.mean(fp == y))
        r["int_accuracy"] = float(np.mean(qp == y))
    return r
