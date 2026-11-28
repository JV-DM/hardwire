"""How big would a model be if EVERY weight were hardwired (fully parallel, no ROM)?

For each weight matrix the hardwired circuit is y = W @ x built from adders.
We compare, on the same model:
    int8 weights, plain          (each weight -> canonical-signed-digit shifted adds)
    int8 weights, shared sums    (cse.optimize)
    low-bit (e.g. ternary) plain
    low-bit, shared sums
Metric: adder bits (sum of the widths of every adder) -- area is proportional to
it; a few blocks are synthesized to convert adder bits into um^2 of IHP SG13G2.

Matrices that read the same input vector are optimized together
(q,k,v share xb; w1,w3 share xb2), so sums can be shared across them.
"""
from __future__ import annotations

import json
import re
import time
from typing import Dict, List

import numpy as np

from .. import cse
from .intmodel import qrow

GROUPS = (("qkv", ("wq", "wk", "wv"), 12), ("wo", ("wo",), 12), ("w13", ("w1", "w3"), 12), ("w2", ("w2",), 12))
_ADD = re.compile(r"wire signed \[(\d+):0\] \w+ = .*? [+-] ")


def adder_bits(verilog: str) -> int:
    return sum(int(m.group(1)) + 1 for m in _ADD.finditer(verilog))


def quantize_group(Wl, bits):
    """per-row symmetric quantization to `bits` (2 = ternary), as the chip uses it."""
    qmax = (1 << (bits - 1)) - 1
    Wq, _ = qrow(Wl, qmax) if bits != 8 else qrow(Wl)
    return Wq


def study(W, bits_list=(8, 2), layers=None, ab=12, use_cse=(False, True), log=print) -> Dict:
    out = {}
    layers = range(W.cfg.n_layers) if layers is None else layers
    for bits in bits_list:
        for use in use_cse:
            key = f"{'int8' if bits == 8 else ('ternary' if bits == 2 else f'int{bits}')}_{'shared' if use else 'plain'}"
            tot = dict(adds=0, adder_bits=0, weights=0, nnz=0, seconds=0.0)
            for l in layers:
                for gname, mats, _ in GROUPS:
                    Wg = np.concatenate([quantize_group(getattr(W, m)[l], bits) for m in mats], 0)
                    t = time.time()
                    v, meta = cse.gen_matrix_block(Wg, f"{gname}{l}", ab, use, registered=False)
                    tot["seconds"] += time.time() - t
                    tot["adds"] += meta["adds_after"]
                    tot["adder_bits"] += adder_bits(v)
                    tot["weights"] += Wg.size
                    tot["nnz"] += meta["nnz"]
            out[key] = tot
            log(f"[area] {key}: {tot}")
    return out
