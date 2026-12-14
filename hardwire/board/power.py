"""Core-supply delivery on the big boards: copper and vias from each point-of-load module to its
die, and an IR-drop check of the result.

Every die draws its whole core current (10 W at 0.75 V: about 13.5 A) from one regulator a couple
of centimetres away. The path is: regulator output pad -> F.Cu pour -> a field of vias -> the
die's island on In4 -> one via per core ball -> the ball. The fan-out alone gives the regulator's
output pad four vias, which would carry over 3 A each; `power_islands` adds an F.Cu pour around the
regulator output and its bulk capacitors with a field of vias down to In4, and a field of ground
vias by the regulator's ground pads for the return current.

`ir_drop` then solves the resistive network of the In4 island (a 0.2 mm grid, the copper between
the antipads of every other net's vias) with the via fields as sources and the die's core balls as
sinks, and reports the worst drop from the regulator's output to a core ball.
"""
import math
from typing import Dict

import numpy as np

from . import pcb as PCB

RHO_CU = 1.72e-5            # ohm mm
PLATING = 0.025             # via barrel plating, mm


def via_ohms(thickness: float = 1.6, drill: float = None) -> float:
    d = drill or PCB.FANOUT_DRILL
    return RHO_CU * thickness / (math.pi * d * PLATING)


def power_islands(B, netcode: Dict[str, int], pitch: float = 1.0, n_core: int = 48, n_gnd: int = 32) -> dict:
    """F.Cu pour + via field from each regulator output to its In4 island, and ground vias next to
    the regulator; the vias avoid every pad, via and track already on the board"""
    pads = PCB._abs_pads(B)
    vr = PCB.FANOUT_VIA / 2
    cl = 0.25                                   # keep zone-clearance distance from other copper
    C = 3.0
    grid = {}

    def add(item, x0, y0, x1, y1):
        for cx in range(int(x0 // C), int(x1 // C) + 1):
            for cy in range(int(y0 // C), int(y1 // C) + 1):
                grid.setdefault((cx, cy), []).append(item)
    for q in pads:
        add(("p", q), q["x"] - q["hw"], q["y"] - q["hh"], q["x"] + q["hw"], q["y"] + q["hh"])
    vias_all = list(getattr(B, "link_geom", ([], []))[0]) + list(getattr(B, "fanout_geom", ([], []))[0])
    for v in vias_all:
        add(("v", v), v[0] - vr, v[1] - vr, v[0] + vr, v[1] + vr)
    segs = [(s[0], s[1], s[2], s[3], s[5], PCB.RULES["track"]) for s in getattr(B, "link_geom", ([], []))[1]]
    segs += [(s[0], s[1], s[2], s[3], s[4], PCB.RULES["power_track"]) for s in getattr(B, "fanout_geom", ([], []))[1]]
    for s in segs:
        add(("s", s), min(s[0], s[2]), min(s[1], s[3]), max(s[0], s[2]), max(s[1], s[3]))

    def free(x, y, net):
        for cx in (int(x // C) - 1, int(x // C), int(x // C) + 1):
            for cy in (int(y // C) - 1, int(y // C), int(y // C) + 1):
                for kind, it in grid.get((cx, cy), ()):
                    if kind == "p":
                        d = PCB._rect_dist(x, y, it) if not it.get("round") else \
                            max(math.hypot(x - it["x"], y - it["y"]) - it["hw"], 0.0)
                        # stay out of every pad, including this net's (no via in a solder pad)
                        if d < vr + (cl if it["net"] != net else 0.1):
                            return False
                    elif kind == "v":
                        if math.hypot(x - it[0], y - it[1]) < 2 * vr + (cl if it[2] != net else 0.25):
                            return False
                    else:
                        if it[4] != net and PCB._pt_seg(x, y, *it[:4]) < vr + it[5] / 2 + cl:
                            return False
        return True

    def field(net, box, centre, n_max, keep_out=None):
        x0, y0, x1, y1 = box
        cand = []
        nx, ny = int((x1 - x0) / pitch), int((y1 - y0) / pitch)
        for a in range(nx + 1):
            for b in range(ny + 1):
                x, y = x0 + a * pitch, y0 + b * pitch
                if keep_out and keep_out[0] - 0.6 < x < keep_out[2] + 0.6 and keep_out[1] - 0.6 < y < keep_out[3] + 0.6:
                    continue
                cand.append((math.hypot(x - centre[0], y - centre[1]), x, y))
        placed = []
        for _, x, y in sorted(cand):
            if len(placed) >= n_max:
                break
            if free(x, y, net):
                v = (round(x, 4), round(y, 4), net)
                placed.append(v)
                add(("v", v), x - vr, y - vr, x + vr, y + vr)
        return placed
    out, new_vias, extra_zones, report = [], [], [], []
    islands = {net: box for net, layer, box in getattr(B, "zones", []) if layer == "In4.Cu"}
    for i, part in enumerate(B.parts):
        if not part.value.startswith("POL-"):
            continue
        mine = {q["pad"].num: q for q in pads if q["i"] == i}
        vout = mine["4"]
        net = vout["net"]
        if net not in islands:
            continue
        # the pour: the output pad, the sense pad and every core-supply capacitor near them
        near = [q for q in pads if q["net"] == net and B.parts[q["i"]].value != B.spec.get("chip_name", "hardwire")
                and math.hypot(q["x"] - vout["x"], q["y"] - vout["y"]) < 20.0]
        bx0 = min(q["x"] - q["hw"] for q in near) - 1.5
        by0 = min(q["y"] - q["hh"] for q in near) - 1.5
        bx1 = max(q["x"] + q["hw"] for q in near) + 1.5
        by1 = max(q["y"] + q["hh"] for q in near) + 1.5
        isl = islands[net]
        box = (round(max(bx0, isl[0] + 0.3), 2), round(max(by0, isl[1] + 0.3), 2),
               round(min(bx1, isl[2] - 0.3), 2), round(min(by1, isl[3] - 0.3), 2))
        extra_zones.append((net, "F.Cu", box))
        cv = field(net, box, (vout["x"], vout["y"]), n_core)
        # ground return next to the regulator's ground pads, outside the core pour
        gnd = [mine[k] for k in ("3", "5") if k in mine]
        gv = []
        for g in gnd:
            gb = (g["x"] - 6.0, g["y"] - 6.0, g["x"] + 6.0, g["y"] + 6.0)
            gv += field("GND", gb, (g["x"], g["y"]), n_gnd // max(1, len(gnd)), keep_out=box)
        for (x, y, n) in cv + gv:
            out.append(f'  (via (at {x:.4f} {y:.4f}) (size {PCB.FANOUT_VIA}) (drill {PCB.FANOUT_DRILL}) '
                       f'(layers "F.Cu" "B.Cu") (net {netcode[n]}) (tstamp {PCB._u()}))')
        new_vias += cv + gv
        report.append((net, len(cv), len(gv)))
    B.power_sexpr = "\n".join(out)
    B.power_vias = new_vias
    B.extra_zones = [(n, l, b, 2, True) for n, l, b in extra_zones]
    # the router must see these vias
    fv, fs = getattr(B, "fanout_geom", ([], []))
    B.fanout_geom = (list(fv) + new_vias, fs)
    return dict(core_vias_min=min(r[1] for r in report) if report else 0,
                gnd_vias_min=min(r[2] for r in report) if report else 0, regulators=len(report))


def ir_drop(B, net: str, amps: float, copper_mm: float = 0.07, cell: float = 0.2, antipad: float = 0.15) -> dict:
    """worst voltage drop (V) from the regulator output to a core ball of one die, through: the
    source via field (F.Cu -> In4), the In4 island and one via per core ball"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    box = next(b for n, l, b in B.zones if n == net and l == "In4.Cu")
    x0, y0, x1, y1 = box
    nx, ny = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    cu = np.ones((ny, nx), bool)
    X = x0 + np.arange(nx) * cell
    Y = y0 + np.arange(ny) * cell
    vr = PCB.FANOUT_VIA / 2
    allv = list(getattr(B, "link_geom", ([], []))[0]) + list(getattr(B, "fanout_geom", ([], []))[0])
    allv += [(x, y, n) for (L, x, y, n) in []]
    mine = []
    for (x, y, n) in allv:
        if not (x0 - 1 < x < x1 + 1 and y0 - 1 < y < y1 + 1):
            continue
        if n == net:
            mine.append((x, y))
            continue
        r = vr + antipad
        i0, i1 = max(0, int((x - r - x0) / cell)), min(nx - 1, int((x + r - x0) / cell) + 1)
        j0, j1 = max(0, int((y - r - y0) / cell)), min(ny - 1, int((y + r - y0) / cell) + 1)
        if i1 < i0 or j1 < j0:
            continue
        XX, YY = np.meshgrid(X[i0:i1 + 1], Y[j0:j1 + 1])
        cu[j0:j1 + 1, i0:i1 + 1] &= np.hypot(XX - x, YY - y) >= r
    # sources: this net's vias near the regulator (the via field and the regulator's pad vias);
    # sinks: this net's vias under the die (one per core ball)
    chip = B.spec.get("chip_name", "hardwire")
    die = [q for q in PCB._abs_pads(B) if q["net"] == net and B.parts[q["i"]].value == chip]
    dx0, dx1 = min(q["x"] for q in die) - 1, max(q["x"] for q in die) + 1
    dy0, dy1 = min(q["y"] for q in die) - 1, max(q["y"] for q in die) + 1
    sinks = [(x, y) for x, y in mine if dx0 <= x <= dx1 and dy0 <= y <= dy1]
    srcs = [(x, y) for x, y in mine if not (dx0 <= x <= dx1 and dy0 <= y <= dy1)]
    idx = -np.ones((ny, nx), np.int64)
    idx[cu] = np.arange(cu.sum())
    n = int(cu.sum())
    g = copper_mm / RHO_CU                       # siemens per square
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for dj, di in ((0, 1), (1, 0)):
        a = cu[:ny - dj, :nx - di] & cu[dj:, di:]
        ia = idx[:ny - dj, :nx - di][a]
        ib = idx[dj:, di:][a]
        rows += [ia, ib]
        cols += [ib, ia]
        vals += [np.full(ia.size, -g), np.full(ia.size, -g)]
        np.add.at(diag, ia, g)
        np.add.at(diag, ib, g)
    rhs = np.zeros(n)
    rv = via_ohms(getattr(B, "thickness", 1.6))

    def node(x, y):
        i, j = int(round((x - x0) / cell)), int(round((y - y0) / cell))
        best = None
        for r in range(0, 6):
            for jj in range(max(0, j - r), min(ny, j + r + 1)):
                for ii in range(max(0, i - r), min(nx, i + r + 1)):
                    if cu[jj, ii] and (best is None or (ii - i) ** 2 + (jj - j) ** 2 < best[0]):
                        best = ((ii - i) ** 2 + (jj - j) ** 2, idx[jj, ii])
            if best:
                return best[1]
        return None
    V0 = 1.0
    sn = [node(x, y) for x, y in srcs]
    for k in sn:
        if k is not None:
            diag[k] += 1 / rv
            rhs[k] += V0 / rv
    kn = [node(x, y) for x, y in sinks]
    per = amps / max(1, len(kn))
    for k in kn:
        if k is not None:
            rhs[k] -= per
    A = sp.csr_matrix((np.concatenate(vals + [diag]),
                       (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
    v = spl.spsolve(A.tocsc(), rhs)
    worst = V0 - (min(v[k] for k in kn if k is not None) - per * rv)
    src_i = [(V0 - v[k]) / rv for k in sn if k is not None]
    return dict(drop_mv=round(float(worst) * 1000, 2), source_vias=len(srcs), sink_vias=len(sinks),
                max_amps_per_source_via=round(float(max(src_i)), 2) if src_i else None,
                amps_per_ball_via=round(per, 3), copper_fraction=round(float(cu.mean()), 2))
