"""A grid router for the big boards.

Freerouting copes well with the small boards but not with a half-metre board carrying tens of
thousands of vias: it spends hours per pass and still leaves most nets unrouted. The big boards
are regular, so a plain maze router does the job:

* four signal layers (F.Cu, In2, In7, B.Cu) on a 0.2 mm grid (tracks end up 0.4 mm apart, the pitch of the fine QFN pins); horizontal is preferred on F.Cu and
  In7, vertical on In2 and B.Cu;
* every piece of copper already on the board (pads, the link wiring, the plane fan-out, holes, the
  board edge) is rasterised into "keep the track centre out" maps, one per layer, and one map for
  via centres; each cell remembers which net is allowed there, so a net may touch its own copper;
* nets are routed shortest first, each one grown as a tree (A* from everything already connected to
  the nearest pin that is not), with a cost for wrong-way tracks, bends and vias;
* pins too small to hold a grid point (fine-pitch QFN pins) get a short straight stub to a free
  grid point next to them, checked exactly against the copper around it.

Clearances are exact for copper on the grid (the router's own tracks and vias) and carry a 0.05 mm
margin for copper off the grid, which covers a track running between two grid points.
"""
import heapq
import math
from typing import Dict, List

import numpy as np

from . import pcb as PCB

SIG = ["F.Cu", "In2.Cu", "In7.Cu", "B.Cu"]
HW = 1.6          # weighted A*: a little longer routes, far fewer cells searched
VERTICAL = [False, True, False, True]


class GridRouter:
    def __init__(self, W: float, H: float, g: float = 0.2, via: float = None, drill: float = None):
        R = PCB.RULES
        self.g, self.W, self.H = g, W, H
        self.nx, self.ny = int(W / g) + 1, int(H / g) + 1
        self.cl, self.tw = R["clearance"], R["track"]
        self.via = via or PCB.FANOUT_VIA
        self.drill = drill or PCB.FANOUT_DRILL
        self.vr = self.via / 2
        self.eps = 0.05
        self.occT = [np.zeros((self.ny, self.nx), np.int32) for _ in SIG]
        self.occV = np.zeros((self.ny, self.nx), np.int32)
        self.nopad = np.zeros((self.ny, self.nx), np.int32)    # no vias in SMD pads
        self.drills = np.zeros((self.ny, self.nx), np.int32)   # no two drills too close, same net or not
        self.prims = {L: {} for L in range(len(SIG))}      # exact copper per layer, spatial hash
        self.holes = {}
        self.out, self.segs, self.vias = [], [], []
        self.via_at = set()
        self.why, self.why_xy = {}, {}
        self.oplog = []
        e = R["edge_clearance"]
        k = int(math.ceil((e + self.tw / 2 + 0.01) / g))
        kv = int(math.ceil((e + self.vr + 0.01) / g))
        for a in self.occT:
            a[:k, :] = a[-k:, :] = a[:, :k] = a[:, -k:] = -1
        o = self.occV
        o[:kv, :] = o[-kv:, :] = o[:, :kv] = o[:, -kv:] = -1

    # ------------------------------------------------------------- copper bookkeeping
    @staticmethod
    def _d_circle(X, Y, cx, cy, r):
        return np.hypot(X - cx, Y - cy) - r

    @staticmethod
    def _d_rect(X, Y, cx, cy, hw, hh):
        return np.hypot(np.maximum(np.abs(X - cx) - hw, 0), np.maximum(np.abs(Y - cy) - hh, 0))

    @staticmethod
    def _d_seg(X, Y, x0, y0, x1, y1, hw):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = np.zeros_like(X) if L2 == 0 else np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0, 1)
        return np.hypot(X - x0 - t * dx, Y - y0 - t * dy) - hw

    def _mark(self, arr, prim, R, net):
        kind = prim[0]
        if kind == "c":
            _, cx, cy, r = prim
            bb = (cx - r, cy - r, cx + r, cy + r)
        elif kind == "r":
            _, cx, cy, hw, hh = prim
            bb = (cx - hw, cy - hh, cx + hw, cy + hh)
        else:
            _, x0, y0, x1, y1, hw = prim
            bb = (min(x0, x1) - hw, min(y0, y1) - hw, max(x0, x1) + hw, max(y0, y1) + hw)
        g = self.g
        i0, j0 = max(0, int((bb[0] - R) / g)), max(0, int((bb[1] - R) / g))
        i1, j1 = min(self.nx - 1, int((bb[2] + R) / g) + 1), min(self.ny - 1, int((bb[3] + R) / g) + 1)
        if i1 < i0 or j1 < j0:
            return
        X, Y = np.meshgrid(np.arange(i0, i1 + 1) * g, np.arange(j0, j1 + 1) * g)
        if kind == "c":
            d = self._d_circle(X, Y, *prim[1:])
        elif kind == "r":
            d = self._d_rect(X, Y, *prim[1:])
        else:
            d = self._d_seg(X, Y, *prim[1:])
        m = d < R
        if not m.any():
            return
        sub = arr[j0:j1 + 1, i0:i1 + 1]
        cur = sub[m]
        sub[m] = np.where((cur == 0) | (cur == net), net, -1)

    def add(self, layers, prim, net, ongrid=False):
        """copper of `net` (-1: no net, blocks everyone) on the given signal layers"""
        eps = 0.0 if ongrid else self.eps
        for L in layers:
            self._mark(self.occT[L], prim, self.cl + self.tw / 2 + eps + 0.002, net)
            self._mark(self.occV, prim, self.cl + self.vr + 0.005, net)
            self._hash(L, prim, net)

    def add_hole(self, x, y, r, net=-1):
        """a drilled hole: copper must keep hole_clearance away on every layer"""
        hc = PCB.RULES["hole_clearance"]
        for L in range(len(SIG)):
            self._mark(self.occT[L], ("c", x, y, r), hc + self.tw / 2 + self.eps, net)
            self._hash(L, ("c", x, y, r + hc - self.cl), net)
        self._mark(self.occV, ("c", x, y, r), hc + self.drill / 2 + 0.005, net)
        self._mark(self.occV, ("c", x, y, r), self.cl + self.vr + 0.005, net)

    def _hash(self, L, prim, net):
        if prim[0] == "s":
            xs, ys = (prim[1], prim[3]), (prim[2], prim[4])
            r = prim[5]
        else:
            xs, ys = (prim[1],), (prim[2],)
            r = prim[3] if prim[0] == "c" else max(prim[3], prim[4])
        for cx in range(int((min(xs) - r) // 2), int((max(xs) + r) // 2) + 1):
            for cy in range(int((min(ys) - r) // 2), int((max(ys) + r) // 2) + 1):
                self.prims[L].setdefault((cx, cy), []).append((prim, net))

    @staticmethod
    def _pd(px, py, prim):
        """distance from a point to a primitive's copper"""
        k = prim[0]
        if k == "c":
            return math.hypot(px - prim[1], py - prim[2]) - prim[3]
        if k == "r":
            return math.hypot(max(abs(px - prim[1]) - prim[3], 0), max(abs(py - prim[2]) - prim[4], 0))
        _, x0, y0, x1, y1, hw = prim
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / L2))
        return math.hypot(px - x0 - t * dx, py - y0 - t * dy) - hw

    def seg_clear(self, L, x0, y0, x1, y1, net, hw=None):
        """exact check of a straight piece of track against the copper of other nets"""
        hw = self.tw / 2 if hw is None else hw
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.02))
        pts = [(x0 + (x1 - x0) * t / n, y0 + (y1 - y0) * t / n) for t in range(n + 1)]
        seen = set()
        for cx in range(int((min(x0, x1) - 1) // 2), int((max(x0, x1) + 1) // 2) + 1):
            for cy in range(int((min(y0, y1) - 1) // 2), int((max(y0, y1) + 1) // 2) + 1):
                for prim, pn in self.prims[L].get((cx, cy), ()):
                    if pn == net and pn != -1 or id(prim) in seen:
                        continue
                    seen.add(id(prim))
                    if min(self._pd(px, py, prim) for px, py in pts) < self.cl + hw - 1e-4:
                        return False
        return 0 <= min(x0, x1) and max(x0, x1) <= self.W and 0 <= min(y0, y1) and max(y0, y1) <= self.H

    # ------------------------------------------------------------- pins
    def terminals(self, pad, net):
        """grid points a route may start or end on for this pad: (L, j, i, stub or None)"""
        g = self.g
        out = []
        for L in pad["layers"]:
            prim = pad["prim"]
            x0, y0, x1, y1 = pad["bb"]
            for i in range(int(math.ceil(x0 / g)), int(math.floor(x1 / g)) + 1):
                for j in range(int(math.ceil(y0 / g)), int(math.floor(y1 / g)) + 1):
                    if 0 <= i < self.nx and 0 <= j < self.ny and self._pd(i * g, j * g, prim) <= -0.02 \
                            and self.occT[L][j, i] in (0, net):
                        out.append((L, j, i, None))
        # also short straight stubs to free grid points nearby (fine-pitch pins: the grid points
        # inside the pad are often hemmed in by the neighbouring pins)
        cx, cy = pad["x"], pad["y"]
        for L in pad["layers"]:
            cand, nst = [], 0
            for i in range(int((cx - 1.5) / g), int((cx + 1.5) / g) + 2):
                for j in range(int((cy - 1.5) / g), int((cy + 1.5) / g) + 2):
                    if 0 <= i < self.nx and 0 <= j < self.ny and self.occT[L][j, i] in (0, net):
                        d = math.hypot(i * g - cx, j * g - cy)
                        if d <= 1.5 and (L, j, i, None) not in out:
                            cand.append((d, i, j))
            for d, i, j in sorted(cand):
                if self.seg_clear(L, cx, cy, i * g, j * g, net):
                    out.append((L, j, i, (cx, cy)))
                    nst += 1
                    if nst >= 6:
                        break
        return out

    # ------------------------------------------------------------- rip-up
    def snapshot(self):
        """remember the board before any routing, so routed nets can be taken out again"""
        self.base_drills = self.drills.copy()
        self.base = ([a.copy() for a in self.occT], self.occV.copy(),
                     {L: {k: list(v) for k, v in d.items()} for L, d in self.prims.items()})

    def rip(self, codes):
        """take the copper of these nets off the board (the rest is laid down again)"""
        codes = set(codes)
        if not any(n in codes for n, _ in self.oplog):
            return
        keep = [op for n, op in self.oplog if n not in codes]
        T, V, P = self.base
        self.occT = [a.copy() for a in T]
        self.occV = V.copy()
        self.drills = self.base_drills.copy()
        self.prims = {L: {k: list(v) for k, v in d.items()} for L, d in P.items()}
        self.out, self.segs, self.vias, self.via_at, self.oplog = [], [], [], set(), []
        for op in keep:
            if op[0] == "t":
                self.track(*op[1:])
            else:
                self.add_via(*op[1:])

    def near_nets(self, x, y, r):
        found = set()
        for (L, a, b, c, d, n) in self.segs:
            if self._pd(x, y, ("s", a, b, c, d, 0.0)) < r:
                found.add(n)
        for (vx, vy, n) in self.vias:
            if math.hypot(vx - x, vy - y) < r:
                found.add(n)
        return found

    # ------------------------------------------------------------- search
    def search(self, sources, targets, net, goal, max_exp=3_000_000):
        nx, ny = self.nx, self.ny
        occT, occV = self.occT, self.occV
        tx, ty = goal
        tset = {(L, j, i) for (L, j, i) in targets}
        best = {}
        parent = {}
        heap = []
        for (L, j, i) in sources:
            s = (L, j, i, 4)
            best[s] = 0.0
            parent[s] = None
            heapq.heappush(heap, (HW * (abs(i - tx) + abs(j - ty)), 0.0, s))
        dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
        n = 0
        while heap:
            f, c, s = heapq.heappop(heap)
            if c > best.get(s, 1e18):
                continue
            L, j, i, d = s
            if (L, j, i) in tset:
                path = []
                while s is not None:
                    path.append(s[:3])
                    s = parent[s]
                return path[::-1]
            n += 1
            if n > max_exp:
                return None
            vert = VERTICAL[L]
            for nd, (di, dj) in enumerate(dirs):
                ni, nj = i + di, j + dj
                if not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                o = occT[L][nj, ni]
                if o != 0 and o != net:
                    continue
                step = 1.0 if (dj != 0) == vert else 2.0
                if d != 4 and d != nd:
                    step += 1.0
                ns = (L, nj, ni, nd)
                nc = c + step
                if nc < best.get(ns, 1e18):
                    best[ns] = nc
                    parent[ns] = s
                    heapq.heappush(heap, (nc + HW * (abs(ni - tx) + abs(nj - ty)), nc, ns))
            ov = occV[j, i]
            # no second via of this path within a drill spacing of the last one
            near_via = False
            p, hops = s, 0
            while hops < 3:
                pp = parent.get(p)
                if pp is None:
                    break
                if pp[0] != p[0] and abs(pp[1] - j) + abs(pp[2] - i) <= 2:
                    near_via = True
                    break
                p, hops = pp, hops + 1
            if not near_via and (ov == 0 or ov == net) and not self.nopad[j, i] and not self.drills[j, i] and \
                    all(a[j, i] == 0 or a[j, i] == net for a in occT):
                for L2 in range(len(SIG)):
                    if L2 == L:
                        continue
                    o = occT[L2][j, i]
                    if o != 0 and o != net:
                        continue
                    ns = (L2, j, i, 4)
                    nc = c + 8.0
                    if nc < best.get(ns, 1e18):
                        best[ns] = nc
                        parent[ns] = s
                        heapq.heappush(heap, (nc + HW * (abs(i - tx) + abs(j - ty)), nc, ns))
        return None

    # ------------------------------------------------------------- committing a route
    def commit(self, path, net, code, stubs):
        g = self.g
        run = [path[0]]

        def flush(run):
            # straight pieces of one layer
            L = run[0][0]
            k = 0
            while k < len(run) - 1:
                m = k + 1
                di, dj = run[m][2] - run[k][2], run[m][1] - run[k][1]
                while m + 1 < len(run) and (run[m + 1][2] - run[m][2], run[m + 1][1] - run[m][1]) == (di, dj):
                    m += 1
                x0, y0, x1, y1 = run[k][2] * g, run[k][1] * g, run[m][2] * g, run[m][1] * g
                self.track(L, x0, y0, x1, y1, net, code, ongrid=True)
                k = m
        for a, b in zip(path, path[1:]):
            if a[0] != b[0]:                      # via
                flush(run)
                self.add_via(a[2] * g, a[1] * g, net, code)
                run = [b]
            else:
                run.append(b)
        flush(run)
        for (L, x0, y0, x1, y1) in stubs:
            self.track(L, x0, y0, x1, y1, net, code, ongrid=False)

    def track(self, L, x0, y0, x1, y1, net, code, ongrid):
        if (x0, y0) == (x1, y1):
            return
        self.oplog.append((net, ("t", L, x0, y0, x1, y1, net, code, ongrid)))
        self.add([L], ("s", x0, y0, x1, y1, self.tw / 2), net, ongrid=ongrid)
        self.segs.append((L, x0, y0, x1, y1, net))
        self.out.append((net, f'  (segment (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) (width {self.tw}) '
                        f'(layer "{SIG[L]}") (net {code}) (tstamp {PCB._u()}))'))

    def add_via(self, x, y, net, code):
        if (round(x, 4), round(y, 4)) in self.via_at:
            return
        self.via_at.add((round(x, 4), round(y, 4)))
        self.oplog.append((net, ("v", x, y, net, code)))
        for L in range(len(SIG)):
            self.add([L], ("c", x, y, self.vr), net, ongrid=True)
        self._mark(self.occV, ("c", x, y, self.drill / 2), PCB.RULES["hole_clearance"] + self.drill / 2 + 0.005, net)
        self._mark(self.drills, ("c", x, y, self.drill / 2), PCB.RULES["hole_clearance"] + self.drill / 2 + 0.005, -1)
        self.vias.append((x, y, net))
        self.out.append((net, f'  (via (at {x:.4f} {y:.4f}) (size {self.via}) (drill {self.drill}) (layers "F.Cu" "B.Cu") '
                        f'(net {code}) (tstamp {PCB._u()}))'))


def _pad_info(q):
    hw, hh = q["hw"], q["hh"]
    if q.get("round"):
        prim = ("c", q["x"], q["y"], hw)
    else:
        prim = ("r", q["x"], q["y"], hw, hh)
    layers = list(range(len(SIG))) if q["kind"] == "thru_hole" else [0]
    return dict(x=q["x"], y=q["y"], prim=prim, layers=layers, bb=(q["x"] - hw, q["y"] - hh, q["x"] + hw, q["y"] + hh))


def route_board(B, netcode: Dict[str, int], skip=(), log=print, max_exp=400_000) -> dict:
    """route every net of the board except the planes, the nets in `skip` and nets already finished;
    returns statistics and leaves the wiring in B.grid_sexpr"""
    W, H = B.size
    G = GridRouter(W, H)
    planes = set(getattr(B, "planes", PCB.PLANES))
    skip = set(skip) | planes
    pads = PCB._abs_pads(B)
    code_of = lambda n: netcode.get(n, 0)
    # existing copper
    for q in pads:
        net = q["net"]
        nid = code_of(net) if net else -1
        if q["kind"] == "np_thru_hole":
            G.add_hole(q["x"], q["y"], max(q["hw"], q["hh"]), -1)
            continue
        info = _pad_info(q)
        G.add(info["layers"], info["prim"], nid)
        if q["kind"] == "smd":
            G._mark(G.nopad, info["prim"], G.vr + 0.01, -1)
        if q["kind"] == "thru_hole" and q["pad"].drill:
            G.add_hole(q["x"], q["y"], max(q["pad"].drill) / 2, nid)
    # pins of the bigger parts (QFN, SOIC, BGA rim): keep a short corridor straight out of each
    # signal pin for its own net, so no other net runs along the front of a pin row and shuts the
    # pins in (longer for fine-pitch pins)
    npads = {}
    for q in pads:
        npads[q["i"]] = npads.get(q["i"], 0) + 1
    for q in pads:
        net = q["net"]
        if not net or net in skip or q["kind"] != "smd" or npads[q["i"]] < 8:
            continue
        fine = min(q["hw"], q["hh"]) < 0.15
        ln = 2.5 if fine else 1.5
        dx, dy = q["x"] - q["cx"], q["y"] - q["cy"]
        vertical = q["hw"] < q["hh"] if abs(q["hw"] - q["hh"]) > 1e-6 else abs(dy) > abs(dx)
        if vertical:
            sy = 1.0 if dy > 0 else -1.0
            x0, y0, x1, y1 = q["x"], q["y"], q["x"], q["y"] + sy * (q["hh"] + ln)
        else:
            sx = 1.0 if dx > 0 else -1.0
            x0, y0, x1, y1 = q["x"], q["y"], q["x"] + sx * (q["hw"] + ln), q["y"]
        G._mark(G.occT[0], ("s", x0, y0, x1, y1, 0.0), G.cl + G.tw / 2 + 0.01, code_of(net))
        G._mark(G.occV, ("s", x0, y0, x1, y1, G.tw / 2), G.cl + G.vr + 0.005, code_of(net))
        # and a via site at the corridor's end, held on every layer, so the pin can always drop to
        # an inner layer even when other nets crowd the front of the pin row
        xe, ye = round(x1 / G.g) * G.g, round(y1 / G.g) * G.g
        for L in range(len(SIG)):
            G._mark(G.occT[L], ("c", xe, ye, G.vr), G.cl + G.tw / 2 + 0.01, code_of(net))
        G._mark(G.occV, ("c", xe, ye, G.vr), G.cl + G.vr + 0.005, code_of(net))
    lv, ls = getattr(B, "link_geom", ([], []))
    for (x, y, net) in lv:
        G.add(range(len(SIG)), ("c", x, y, PCB.FANOUT_VIA / 2), code_of(net))
    for (x0, y0, x1, y1, layer, net) in ls:
        G.add([SIG.index(layer)], ("s", x0, y0, x1, y1, PCB.RULES["track"] / 2), code_of(net))
    fv, fs = getattr(B, "fanout_geom", ([], []))
    for (x, y, net) in fv:
        G.add(range(len(SIG)), ("c", x, y, PCB.FANOUT_VIA / 2), code_of(net))
    for (x0, y0, x1, y1, net) in fs:
        G.add([0], ("s", x0, y0, x1, y1, PCB.RULES["power_track"] / 2), code_of(net))
    # nets to route
    by = {}
    for q in pads:
        if q["net"] and q["net"] not in skip and q["kind"] != "np_thru_hole":
            by.setdefault(q["net"], []).append(q)
    todo = []
    for net, qs in by.items():
        if len(qs) < 2:
            continue
        xs, ys = [q["x"] for q in qs], [q["y"] for q in qs]
        # nets on fine-pitch parts first (their pins have the fewest ways out), then shortest first
        fine = any(min(q["hw"], q["hh"]) < 0.15 for q in qs)
        todo.append((0 if fine else 1, max(xs) - min(xs) + max(ys) - min(ys), net))
    todo.sort()
    G.snapshot()
    failed = []
    for *_, net in todo:
        if not route_net(G, net, code_of(net), [_pad_info(q) for q in by[net]], max_exp):
            G.rip([code_of(net)])                 # no half-routed nets on the board
            failed.append(net)
    # rip-up and reroute: a net that could not reach a pin takes out the nets routed around that
    # pin, goes first, and they are routed again after it
    rank = {net: k for k, (*_, net) in enumerate(todo)}
    name_of = {code_of(n): n for n in by}
    queue, failed, tries = list(failed), [], {}
    if queue:
        log(f"grid router: rip-up and reroute for {len(queue)} nets")
    while queue:
        net = queue.pop(0)
        tries[net] = tries.get(net, 0) + 1
        xy = G.why_xy.get(net)
        victims = set()
        for (x, y) in xy or []:
            victims |= G.near_nets(x, y, 2.5)
        victims.discard(code_of(net))
        G.rip(victims)
        ok = route_net(G, net, code_of(net), [_pad_info(q) for q in by[net]], max_exp * 4)
        if not ok:
            G.rip([code_of(net)])
        for v in sorted((name_of[c] for c in victims), key=lambda n: rank[n]):
            if not route_net(G, v, code_of(v), [_pad_info(q) for q in by[v]], max_exp * 4):
                G.rip([code_of(v)])
                tries[v] = tries.get(v, 0) + 1
                (queue if tries[v] < 4 else failed).append(v)
        if not ok:
            (queue if tries[net] < 4 else failed).append(net)
    done = len(todo) - len(failed)
    # a net that could not be finished keeps none of its copper (whoever routes it next starts clean)
    bad = {code_of(n) for n in failed}
    B.grid_sexpr = "\n".join(t for n, t in G.out if n not in bad)
    B.grid_done = [n for *_, n in todo if n not in failed]
    B.grid_why = {n: G.why.get(n) for n in failed}
    B._grid = G
    return dict(nets=len(todo), routed=done, failed=failed, segments=len(G.segs), vias=len(G.vias))


def route_net(G: GridRouter, net: str, code: int, pins: List[dict], max_exp: int) -> bool:
    g = G.g
    # snapshot so a net that fails leaves nothing behind
    terms = [G.terminals(p, code) for p in pins]
    if any(not t for t in terms):
        bad = [p for p, t in zip(pins, terms) if not t]
        G.why_xy[net] = [(p["x"], p["y"]) for p in bad]
        G.why[net] = "no access to pin at " + ", ".join(f"({p['x']:.2f},{p['y']:.2f})" for p, t in zip(pins, terms) if not t)
        return False
    # start from the pin nearest the middle
    cx = sum(p["x"] for p in pins) / len(pins)
    cy = sum(p["y"] for p in pins) / len(pins)
    order = sorted(range(len(pins)), key=lambda k: math.hypot(pins[k]["x"] - cx, pins[k]["y"] - cy))
    first = order[0]
    tree = {(L, j, i) for (L, j, i, st) in terms[first]}
    stub_of = {}
    for (L, j, i, st) in terms[first]:
        if st:
            stub_of[(L, j, i)] = (L, st[0], st[1], i * g, j * g)
    connected = [first]
    left = set(range(len(pins))) - {first}
    paths, stubs = [], []
    first_stub_used = False
    while left:
        k = min(left, key=lambda k: min(math.hypot(pins[k]["x"] - pins[c]["x"], pins[k]["y"] - pins[c]["y"])
                                        for c in connected))
        tg = {(L, j, i): st for (L, j, i, st) in terms[k]}
        goal = (int(round(pins[k]["x"] / g)), int(round(pins[k]["y"] / g)))
        path = G.search(list(tree), list(tg), code, goal, max_exp)
        if path is None:
            G.why_xy[net] = [(p["x"], p["y"]) for p in pins]
            G.why[net] = f"no path to pin at ({pins[k]['x']:.2f},{pins[k]['y']:.2f}) after {len(connected)} of {len(pins)}"
            return False if not paths else _commit_partial(G, net, code, paths, stubs)
        end = path[-1]
        st = tg[end]
        if st:
            stubs.append((end[0], st[0], st[1], end[2] * g, end[1] * g))
        start = path[0]
        if start in stub_of and not first_stub_used and len(connected) == 1:
            stubs.append(stub_of[start])
            first_stub_used = True
        paths.append(path)
        if len(connected) == 1:
            tree = set()                          # only the pin-1 terminal actually used stays
        # commit right away so the next leg can use this copper (and others see it)
        G.commit(path, code, code, [])
        tree.update(path)
        connected.append(k)
        left.discard(k)
    for s in stubs:
        G.track(s[0], s[1], s[2], s[3], s[4], code, code, ongrid=False)
    return True


def _commit_partial(G, net, code, paths, stubs):
    """a multi-pin net that could only be partly routed: keep what was routed (KiCad reports the
    rest as unconnected) and the stubs of the routed legs"""
    for s in stubs:
        G.track(s[0], s[1], s[2], s[3], s[4], code, code, ongrid=False)
    return False
