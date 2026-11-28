"""Intermediate representation.

Every supported network is lowered to a chain of fully-connected layers
(Dense).  Convolutions are lowered to sparse Dense layers, so the hardware
generators only ever see one kind of layer.  Because weights are fixed in
silicon, sparsity is free: zero weights simply produce no hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Dense:
    W: np.ndarray            # float, shape (out, in)
    b: np.ndarray            # float, shape (out,)
    relu: bool = False
    name: str = ""

    @property
    def n_in(self) -> int:
        return self.W.shape[1]

    @property
    def n_out(self) -> int:
        return self.W.shape[0]


@dataclass
class FloatModel:
    layers: List[Dense]
    input_shape: Tuple[int, ...]
    source: str = ""

    @property
    def n_in(self) -> int:
        return self.layers[0].n_in

    @property
    def n_out(self) -> int:
        return self.layers[-1].n_out

    def forward(self, x: np.ndarray, return_all: bool = False):
        """x: (batch, n_in) float.  Returns logits (and per-layer outputs)."""
        x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        outs = []
        for L in self.layers:
            x = x @ L.W.T + L.b
            if L.relu:
                x = np.maximum(x, 0.0)
            outs.append(x)
        return (x, outs) if return_all else x

    def summary(self) -> str:
        lines = [f"FloatModel from {self.source or '?'}  input shape {self.input_shape}"]
        for i, L in enumerate(self.layers):
            nz = int(np.count_nonzero(L.W))
            lines.append(f"  L{i} {L.name or 'dense'}: {L.n_in} -> {L.n_out}"
                         f"{' +relu' if L.relu else ''}  ({nz} nonzero weights)")
        return "\n".join(lines)


def conv2d_to_dense(Wc: np.ndarray, bc: Optional[np.ndarray], in_chw: Tuple[int, int, int],
                    stride=(1, 1), pads=(0, 0, 0, 0), dilation=(1, 1), group: int = 1):
    """Lower a Conv2D (ONNX semantics, NCHW) to an exact sparse dense matrix.

    pads = (top, left, bottom, right).  Returns (W_dense, b_dense, out_chw).
    """
    K, Cg, kh, kw = Wc.shape
    C, H, Wd = in_chw
    assert C == Cg * group, "channel/group mismatch"
    sh, sw = stride
    dh, dw = dilation
    pt, pl, pb, pr = pads
    Ho = (H + pt + pb - dh * (kh - 1) - 1) // sh + 1
    Wo = (Wd + pl + pr - dw * (kw - 1) - 1) // sw + 1
    Wdense = np.zeros((K * Ho * Wo, C * H * Wd))
    bdense = np.zeros(K * Ho * Wo)
    kpg = K // group
    for k in range(K):
        g = k // kpg
        for oy in range(Ho):
            for ox in range(Wo):
                row = (k * Ho + oy) * Wo + ox
                bdense[row] = 0.0 if bc is None else bc[k]
                for cg in range(Cg):
                    c = g * Cg + cg
                    for ky in range(kh):
                        iy = oy * sh - pt + ky * dh
                        if iy < 0 or iy >= H:
                            continue
                        for kx in range(kw):
                            ix = ox * sw - pl + kx * dw
                            if ix < 0 or ix >= Wd:
                                continue
                            Wdense[row, (c * H + iy) * Wd + ix] += Wc[k, cg, ky, kx]
    return Wdense, bdense, (K, Ho, Wo)
