"""Shared partial sums for hardwired matrix-vector products (common subexpression
elimination for constant matrix-vector multiplication).

Every output row  y_r = sum_i W[r,i] * x_i  is first written as signed, shifted
atoms (canonical signed digits: W = sum s * 2^k).  Then, greedily, the pair
pattern  a + s * (b << d)  that occurs in the most rows is built ONCE as a new
signal and substituted in every row that contains it.  New signals can pair
with others, so larger shared sums grow out of repeated pairs.  The circuit
computes exactly the same integers; only the number of adders shrinks.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .quantize import bits_signed
from .verilog import csd, sconst


@dataclass
class CSEResult:
    n_in: int
    defs: List[Tuple[int, int, int, int]]              # new var v = a + s * (b << d): (a, b, d, s)
    rows: List[Dict[Tuple[int, int], int]]             # per row: {(var, shift): sign}
    adds_before: int
    ranges: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def adds_after(self):
        return len(self.defs) + sum(max(0, len(r) - 1) for r in self.rows)


def _key(a, sa, b, sb):
    """Normalised pair key for atoms a=(var,shift), b=(var,shift) with signs."""
    if (a[1], a[0]) > (b[1], b[0]):
        a, sa, b, sb = b, sb, a, sa
    return (a[0], b[0], b[1] - a[1], sa * sb), a, sa   # pattern, the lower atom, its sign


def optimize(W: np.ndarray, min_count: int = 2, max_new: int = 10 ** 9) -> CSEResult:
    W = np.asarray(W, np.int64)
    n_rows, n_in = W.shape
    rows: List[Dict[Tuple[int, int], int]] = []
    for r in range(n_rows):
        d = {}
        for i in np.nonzero(W[r])[0]:
            for s, k in csd(int(W[r, i])):
                d[(int(i), k)] = s
        rows.append(d)
    adds_before = sum(max(0, len(r) - 1) for r in rows)

    # pair index: pattern -> set of rows containing it
    idx: Dict[tuple, set] = defaultdict(set)

    def pairs_of_row(r, only=None):
        items = list(rows[r].items())
        if only is None:
            for x in range(len(items)):
                for y in range(x + 1, len(items)):
                    yield _key(items[x][0], items[x][1], items[y][0], items[y][1])[0]
        else:
            s0 = rows[r][only]
            for a, sa in items:
                if a != only:
                    yield _key(only, s0, a, sa)[0]

    for r in range(n_rows):
        for k in pairs_of_row(r):
            idx[k].add(r)
    heap = [(-len(v), k) for k, v in idx.items() if len(v) >= min_count]
    heapq.heapify(heap)

    defs = []
    nvar = n_in
    while heap and len(defs) < max_new:
        negc, key = heapq.heappop(heap)
        cur = len(idx.get(key, ()))
        if cur < min_count:
            continue
        if cur != -negc:                      # stale entry: re-push with the true count
            heapq.heappush(heap, (-cur, key))
            continue
        va, vb, d, s = key
        new = nvar
        nvar += 1
        defs.append((va, vb, d, s))
        for r in list(idx[key]):
            row = rows[r]
            # find one instance: atoms (va, k) and (vb, k + d) with sign relation s
            inst = None
            for (v, k), sg in row.items():
                if v == va and (vb, k + d) in row and (v, k) != (vb, k + d) and row[(vb, k + d)] * sg == s:
                    inst = ((v, k), sg, (vb, k + d))
                    break
            if inst is None:
                idx[key].discard(r)
                continue
            a, sa, b = inst
            # remove pairs involving a and b
            for k2 in list(pairs_of_row(r, only=a)):
                idx[k2].discard(r)
            for k2 in list(pairs_of_row(r, only=b)):
                if r in idx[k2]:
                    idx[k2].discard(r)
            del row[a]
            del row[b]
            # a re-added pair may still exist through other atom pairs: rebuild this row's pairs fully
            natom = (new, a[1])
            row[natom] = sa
            touched = set()
            for k2 in pairs_of_row(r):
                if r not in idx[k2]:
                    idx[k2].add(r)
                    touched.add(k2)
            for k2 in touched:
                if len(idx[k2]) >= min_count:
                    heapq.heappush(heap, (-len(idx[k2]), k2))
        # rows that lost a pair through removal may still contain it via other atoms: recheck cheaply
    res = CSEResult(n_in, defs, rows, adds_before)
    return res


def evaluate(res: CSEResult, x: np.ndarray) -> np.ndarray:
    """Compute the outputs from the optimized structure (to check it equals W @ x)."""
    x = np.asarray(x, np.int64)
    vals = [int(v) for v in x]
    for a, b, d, s in res.defs:
        vals.append(vals[a] + s * (vals[b] << d))
    return np.array([sum(sg * (vals[v] << k) for (v, k), sg in row.items()) for row in res.rows], np.int64)


def var_ranges(res: CSEResult, lo_in: int, hi_in: int):
    rng = [(lo_in, hi_in)] * res.n_in
    for a, b, d, s in res.defs:
        la, ha = rng[a]
        lb, hb = rng[b]
        lb, hb = lb << d, hb << d
        rng.append((la + lb, ha + hb) if s > 0 else (la - hb, ha - lb))
    res.ranges = rng
    return rng


def gen_matrix_block(W: np.ndarray, name: str, ab: int, use_cse: bool, lo_in=None, hi_in=None,
                     registered: bool = True) -> Tuple[str, Dict]:
    """A hardwired y = W @ x block: x is n_in signed ab-bit inputs, y the exact accumulators.

    registered=True puts flip-flops on inputs and outputs so synthesis sees a realistic block.
    """
    from .verilog import _adder_tree
    W = np.asarray(W, np.int64)
    n_rows, n_in = W.shape
    lo_in = -(1 << (ab - 1)) if lo_in is None else lo_in
    hi_in = (1 << (ab - 1)) - 1 if hi_in is None else hi_in
    if use_cse:
        res = optimize(W)
    else:
        res = optimize(W, max_new=0)
    rng = var_ranges(res, lo_in, hi_in)
    accs = []
    for r in range(n_rows):
        pos = np.clip(W[r], 0, None).sum() * hi_in + np.clip(W[r], None, 0).sum() * lo_in
        neg = np.clip(W[r], 0, None).sum() * lo_in + np.clip(W[r], None, 0).sum() * hi_in
        accs.append((int(neg), int(pos)))
    OW = max(bits_signed(lo, hi) for lo, hi in accs)
    v = [f"// hardwired matrix block {name}: {n_rows}x{n_in}, {'shared partial sums' if use_cse else 'no sharing'}\n"
         f"// adders: {res.adds_after} (without sharing: {res.adds_before})\n`default_nettype none\n"
         f"module {name}(input wire clk, input wire [{n_in * ab - 1}:0] x_in, output wire [{n_rows * OW - 1}:0] y_out);\n"]
    if registered:
        v.append(f"  reg [{n_in * ab - 1}:0] xr;\n  always @(posedge clk) xr <= x_in;\n")
    else:
        v.append(f"  wire [{n_in * ab - 1}:0] xr = x_in;\n")
    for i in range(n_in):
        v.append(f"  wire signed [{ab - 1}:0] v{i} = xr[{i * ab + ab - 1}:{i * ab}];\n")
    for j, (a, b, d, s) in enumerate(res.defs):
        vid = n_in + j
        lo, hi = rng[vid]
        w = bits_signed(lo, hi)
        op = "+" if s > 0 else "-"
        rhs = f"v{b}" if d == 0 else f"(v{b} <<< {d})"
        v.append(f"  wire signed [{w - 1}:0] v{vid} = v{a} {op} {rhs};\n")
    outs = []
    for r, row in enumerate(res.rows):
        terms = []
        for (var, k), sg in sorted(row.items()):
            lo, hi = rng[var]
            w = bits_signed(lo, hi)
            terms.append((sg, f"v{var}", w, lo << k, hi << k, k))
        _adder_tree(v, f"t{r}", terms, 0, f"y{r}", OW)
        outs.append(f"y{r}")
    if registered:
        v.append(f"  reg [{n_rows * OW - 1}:0] yr;\n  always @(posedge clk) yr <= {{{', '.join(reversed(outs))}}};\n"
                 f"  assign y_out = yr;\n")
    else:
        v.append(f"  assign y_out = {{{', '.join(reversed(outs))}}};\n")
    v.append("endmodule\n`default_nettype wire\n")
    return "".join(v), dict(adds_before=res.adds_before, adds_after=res.adds_after, new_signals=len(res.defs),
                            out_bits=OW, nnz=int(np.count_nonzero(W)), res=res)
