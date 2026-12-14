"""Placement and the KiCad board file (.kicad_pcb, KiCad 7 format).

Four copper layers: F.Cu signals, In1.Cu ground plane, In2.Cu supply planes (+1V2 under the dies,
+3V3 elsewhere), B.Cu signals. Big parts sit at fixed spots of a strip layout (power entry and
host bridge on the left, the dies in a row, link out on the right); every small part is placed
next to the pin it serves (decoupling capacitors at the supply pins) by a collision-free search
spiralling out from that pin.
"""
from __future__ import annotations

import math
import uuid
from typing import Dict, List, Tuple

from . import parts as PT
from .design import Board

STACK4 = [("F.Cu", "signal"), ("In1.Cu", "power"), ("In2.Cu", "power"), ("B.Cu", "signal")]
USER_LAYERS = """    (32 "B.Adhes" user "B.Adhesive")
    (33 "F.Adhes" user "F.Adhesive")
    (34 "B.Paste" user)
    (35 "F.Paste" user)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (40 "Dwgs.User" user "User.Drawings")
    (41 "Cmts.User" user "User.Comments")
    (44 "Edge.Cuts" user)
    (45 "Margin" user)
    (46 "B.CrtYd" user "B.Courtyard")
    (47 "F.CrtYd" user "F.Courtyard")
    (48 "B.Fab" user)
    (49 "F.Fab" user)"""


def layers_sexpr(stack):
    ids = [0] + list(range(1, len(stack) - 1)) + [31]
    cu = "\n".join(f'    ({i} "{n}" {t})' for i, (n, t) in zip(ids, stack))
    return "  (layers\n" + cu + "\n" + USER_LAYERS + "\n  )"


def stackup_sexpr(stack, thickness=1.6, copper=None):
    n = len(stack)
    d = (thickness - 0.07 - 0.035 * 2 - 0.0175 * (n - 2)) / (n - 1)
    rows = ['      (layer "F.SilkS" (type "Top Silk Screen"))', '      (layer "F.Paste" (type "Top Solder Paste"))',
            '      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01))']
    for i, (name, _) in enumerate(stack):
        t = (copper or {}).get(name, 0.035 if i in (0, n - 1) else 0.0175)
        rows.append(f'      (layer "{name}" (type "copper") (thickness {t}))')
        if i < n - 1:
            kind = "core" if i % 2 else "prepreg"
            rows.append(f'      (layer "dielectric {i + 1}" (type "{kind}") (thickness {d:.4f}) (material "FR4") '
                        f'(epsilon_r 4.4) (loss_tangent 0.02))')
    rows += ['      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01))',
             '      (layer "B.Paste" (type "Bottom Solder Paste"))', '      (layer "B.SilkS" (type "Bottom Silk Screen"))',
             '      (copper_finish "ENIG")']
    return "    (stackup\n" + "\n".join(rows) + "\n    )"

# 4-layer prototype rules (JLCPCB / PCBWay standard 4-layer capability: 0.1 mm track and gap, 0.2 mm drill)
RULES = dict(clearance=0.127, track=0.15, via=0.5, drill=0.25, power_track=0.25, min_track=0.1,
             min_via=0.45, min_drill=0.2, hole_clearance=0.25, edge_clearance=0.3)
POWER_NETS = ("GND", "+5V", "+3V3", "+1V2")       # +1V1 (RP2040 core, tens of mA) is a signal-class net
PLANES = {"GND": "In1.Cu", "+3V3": "In2.Cu"}
FANOUT_VIA, FANOUT_DRILL = 0.45, 0.2


def _u():
    return str(uuid.uuid4())


class Placer:
    def __init__(self, w, h, margin=1.0):
        self.w, self.h, self.margin = w, h, margin
        self.boxes: List[Tuple[float, float, float, float]] = []

    @staticmethod
    def extent(fp: PT.Footprint, rot: int):
        xs = [p.x - p.w / 2 for p in fp.pads] + [p.x + p.w / 2 for p in fp.pads] + [-fp.body[0] / 2, fp.body[0] / 2]
        ys = [p.y - p.h / 2 for p in fp.pads] + [p.y + p.h / 2 for p in fp.pads] + [-fp.body[1] / 2, fp.body[1] / 2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if rot % 180:
            x0, x1, y0, y1 = y0, y1, x0, x1
        return x0, y0, x1, y1

    def free(self, box, gap=0.6):
        x0, y0, x1, y1 = box
        if x0 < self.margin or y0 < self.margin or x1 > self.w - self.margin or y1 > self.h - self.margin:
            return False
        return all(x1 + gap <= b[0] or b[2] + gap <= x0 or y1 + gap <= b[1] or b[3] + gap <= y0 for b in self.boxes)

    def put(self, fp, x, y, rot=0, force=False):
        e = self.extent(fp, rot)
        box = (x + e[0], y + e[1], x + e[2], y + e[3])
        if not force and not self.free(box):
            return False
        self.boxes.append(box)
        return True

    def near(self, fp, x, y, step=0.25, rmax=14.0):
        for r in [i * step for i in range(int(rmax / step))]:
            n = max(8, int(2 * math.pi * r / step))
            for i in range(n):
                a = 2 * math.pi * i / n
                for rot in (0, 90):
                    px, py = round((x + r * math.cos(a)) / 0.05) * 0.05, round((y + r * math.sin(a)) / 0.05) * 0.05
                    if self.put(fp, px, py, rot):
                        return px, py, rot
        raise RuntimeError(f"no room for {fp.name} near ({x:.1f}, {y:.1f})")


def pad_xy(fp: PT.Footprint, num: str, x, y, rot):
    p = next(p for p in fp.pads if p.num == num)
    return rotate(p.x, p.y, rot, x, y)


def rotate(px, py, rot, x=0.0, y=0.0):
    """KiCad footprint rotation (counter-clockwise on screen, y down)"""
    a = math.radians(rot)
    return x + px * math.cos(a) + py * math.sin(a), y - px * math.sin(a) + py * math.cos(a)


def place(B: Board) -> Tuple[float, float]:
    n = B.spec["dies"]
    W = max(70.0, 50.0 + 24.0 * n)
    H = 50.0
    P = Placer(W, H)
    pos: Dict[int, Tuple[float, float, int]] = {}
    fixed = {}
    holes = B.groups["holes"]
    for i, (x, y) in zip(holes, [(3.5, 3.5), (W - 3.5, 3.5), (3.5, H - 3.5), (W - 3.5, H - 3.5)]):
        fixed[i] = (x, y, 0)
    # power entry bottom-left: USB-C flush with the bottom edge, regulators above it
    pw = B.groups["power"]
    usb = pw[0]
    fixed[usb] = (14.0, H - 3.75, 0)
    regs = [i for i in pw if B.parts[i].ref == "U"]
    for j, i in enumerate(regs):
        fixed[i] = (8.0 + 9.0 * j, H - 15.0, 0)
    mcu_group = B.groups["mcu"]
    mcu = next(i for i in mcu_group if B.parts[i].value == "RP2040")
    fixed[mcu] = (19.0, 16.0, 0)
    flash = next(i for i in mcu_group if B.parts[i].value == "W25Q16JV")
    fixed[flash] = (7.0, 16.0, 0)
    swd = next(i for i in mcu_group if B.parts[i].value == "SWD")
    fixed[swd] = (11.0, 4.0, 90)
    chips = []
    for k in range(n):
        u = next(i for i in B.groups[f"die{k}"] if B.parts[i].ref == "U")
        fixed[u] = (42.0 + 24.0 * k, 20.0, 0)
        chips.append(u)
    lk = B.groups["links"]
    fixed[lk[0]] = (36.0, H - 6.5, 90)              # link in: below die 0
    fixed[lk[1]] = (W - 6.0, 22.0, 0)               # link out: right edge
    for i, (x, y, r) in fixed.items():
        P.put(B.parts[i].footprint, x, y, r, force=True)
        pos[i] = (x, y, r)
    # every remaining part next to the pad it serves (decoupling first: they matter most)
    rest = [i for i in range(len(B.parts)) if i not in pos]
    rest.sort(key=lambda i: (0 if B.parts[i].ref == "C" else 1, i))
    for i in rest:
        a = B.anchors.get(i)
        if a:
            ai, an = a
            if ai not in pos:
                continue
            ax, ay, ar = pos[ai]
            px, py = pad_xy(B.parts[ai].footprint, an, ax, ay, ar)
            # start just outside the anchor body, on the side of the pad
            cx, cy = ax, ay
            dx, dy = px - cx, py - cy
            d = math.hypot(dx, dy) or 1.0
            ex = max(Placer.extent(B.parts[ai].footprint, ar)[2:]) + (2.0 if B.parts[ai].ref == "U" else 1.2)
            tx, ty = cx + dx / d * ex, cy + dy / d * ex
        else:
            g = next(gr for gr, m in B.groups.items() if i in m)
            tx, ty = {"power": (12, H - 12), "mcu": (19, 16)}.get(g, (W / 2, H / 2))
        pos[i] = P.near(B.parts[i].footprint, tx, ty)
    for i in range(len(B.parts)):
        if i not in pos:          # anchored to a part placed later
            ai, an = B.anchors[i]
            ax, ay, ar = pos[ai]
            px, py = pad_xy(B.parts[ai].footprint, an, ax, ay, ar)
            pos[i] = P.near(B.parts[i].footprint, px, py)
    B.pos = pos
    B.size = (W, H)
    return W, H


# ------------------------------------------------------------------ writer
def _pad_sexpr(p: PT.Pad, net: str, netcode: Dict[str, int], rot: int) -> str:
    layers = {"smd": '"F.Cu" "F.Paste" "F.Mask"' if p.paste else '"F.Cu" "F.Mask"',
              "thru_hole": '"*.Cu" "*.Mask"', "np_thru_hole": '"*.Cu" "*.Mask"'}[p.kind]
    shape = p.shape
    s = f'    (pad "{p.num}" {p.kind} {shape} (at {p.x:.4f} {p.y:.4f} {rot}) (size {p.w:.4f} {p.h:.4f})'
    if p.drill:
        dx, dy = p.drill
        s += f" (drill oval {dx:.3f} {dy:.3f})" if p.shape == "oval" and dx != dy else f" (drill {dx:.3f})"
    s += f" (layers {layers})"
    if shape == "roundrect":
        s += " (roundrect_rratio 0.25)"
    if net and p.kind != "np_thru_hole":
        s += f' (net {netcode[net]} "{net}")'
    return s + f" (tstamp {_u()}))"


def footprint_sexpr(part: PT.Part, x, y, rot, netcode) -> str:
    fp = part.footprint
    bw, bh = fp.body
    ext = Placer.extent(fp, 0)
    cy = (fp.ref_y if fp.ref_y is not None else ext[1] - 0.8)
    lines = [f'  (footprint "hardwire:{fp.name}" (layer "F.Cu") (at {x:.4f} {y:.4f} {rot})',
             f'    (property "Reference" "{part.refdes}") (property "Value" "{part.value}")',
             f'    (attr {"smd" if all(p.kind == "smd" for p in fp.pads) else "through_hole"})',
             f'    (fp_text reference "{part.refdes}" (at 0 {cy:.3f} {rot}) (layer "F.SilkS") (effects (font (size 0.6 0.6) (thickness 0.1))) (tstamp {_u()}))',
             f'    (fp_text value "{part.value}" (at 0 {ext[3] + 0.8:.3f} {rot}) (layer "F.Fab") (effects (font (size 0.6 0.6) (thickness 0.1))) (tstamp {_u()}))',
             f'    (fp_rect (start {-bw / 2:.3f} {-bh / 2:.3f}) (end {bw / 2:.3f} {bh / 2:.3f}) (stroke (width 0.1) (type solid)) (fill none) (layer "F.Fab") (tstamp {_u()}))',
             f'    (fp_rect (start {ext[0] - 0.25:.3f} {ext[1] - 0.25:.3f}) (end {ext[2] + 0.25:.3f} {ext[3] + 0.25:.3f}) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd") (tstamp {_u()}))']
    if fp.pin1_mark and fp.pads:
        p1 = fp.pads[0]
        lines.append(f'    (fp_circle (center {p1.x - (0.7 if abs(p1.x) >= abs(p1.y) else 0):.3f} '
                     f'{p1.y - (0.7 if abs(p1.y) > abs(p1.x) else 0):.3f}) (end {p1.x - (0.7 if abs(p1.x) >= abs(p1.y) else 0) + 0.12:.3f} '
                     f'{p1.y - (0.7 if abs(p1.y) > abs(p1.x) else 0):.3f}) (stroke (width 0.2) (type solid)) (fill solid) (layer "F.SilkS") (tstamp {_u()}))')
    for p in fp.pads:
        lines.append(_pad_sexpr(p, part.nets.get(p.num), netcode, rot))
    lines.append("  )")
    return "\n".join(lines)


def zone(net, code, layer, box, prio=0, clearance=0.25, width=0.25, solid=False):
    x0, y0, x1, y1 = box
    return (f'  (zone (net {code}) (net_name "{net}") (layer "{layer}") (tstamp {_u()}) (hatch edge 0.5) (priority {prio})\n'
            f'    (connect_pads {"yes " if solid else ""}(clearance {clearance}))\n'
            f'    (min_thickness {width}) (filled_areas_thickness no)\n'
            f'    (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))\n'
            f'    (polygon (pts (xy {x0} {y0}) (xy {x1} {y0}) (xy {x1} {y1}) (xy {x0} {y1})))\n  )')


def write_pcb(B: Board, path: str, routes: str = "", outer_gnd: bool = False):
    W, H = B.size
    nets = B.nets()
    netcode = {n: i + 1 for i, n in enumerate(nets)}
    R = RULES
    out = [f'(kicad_pcb (version 20221018) (generator hardwire)',
           f'  (general (thickness {getattr(B, "thickness", 1.6)}))', '  (paper "A4")', layers_sexpr(getattr(B, "stack", STACK4)),
           f'''  (setup
{stackup_sexpr(getattr(B, "stack", STACK4), getattr(B, "thickness", 1.6), getattr(B, "copper", None))}
    (pad_to_mask_clearance 0)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000)
      (disableapertmacros false) (usegerberextensions false) (usegerberattributes true) (usegerberadvancedattributes true)
      (creategerberjobfile true) (dashed_line_dash_ratio 12.0) (dashed_line_gap_ratio 3.0) (svgprecision 4)
      (plotframeref false) (viasonmask false) (mode 1) (useauxorigin false) (hpglpennumber 1) (hpglpenspeed 20)
      (hpglpendiameter 15.0) (dxfpolygonmode true) (dxfimperialunits true) (dxfusepcbnewfont true) (psnegative false)
      (psa4output false) (plotreference true) (plotvalue true) (plotinvisibletext false) (sketchpadsonfab false)
      (subtractmaskfromsilk false) (outputformat 1) (mirror false) (drillshape 0) (scaleselection 1) (outputdirectory "gerbers/"))
  )''',
           '  (net 0 "")'] + [f'  (net {c} "{n}")' for n, c in netcode.items()]
    for i, part in enumerate(B.parts):
        x, y, r = B.pos[i]
        out.append(footprint_sexpr(part, x, y, r, netcode))
    out.append(f'  (gr_rect (start 0 0) (end {W} {H}) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts") (tstamp {_u()}))')
    out.append(f'  (gr_text "{B.name}  -  hardwire board, {B.spec["dies"]} die(s)" (at {W / 2:.1f} {H - 1.6:.1f}) (layer "F.SilkS") '
               f'(tstamp {_u()}) (effects (font (size 1 1) (thickness 0.15))))')
    e = 0.5
    zones = getattr(B, "zones", None) or [
        ("GND", "In1.Cu", (e, e, W - e, H - e)),
        # In2.Cu: +3V3 everywhere; the 1.2 V core supply is routed as tracks (power class)
        ("+3V3", "In2.Cu", (e, e, W - e, H - e))]
    # big boards: rows of BGA fan-out vias sit 1 mm apart, so the planes need a tighter clearance to
    # flow between them (0.15 mm clearance and minimum width leave a 0.25 mm neck between two vias)
    zc = 0.15 if getattr(B, "big", False) else 0.25
    for net, layer, box in zones:
        out.append(zone(net, netcode[net], layer, box, clearance=zc, width=zc))
    if outer_gnd:
        out.append(zone("GND", netcode["GND"], "F.Cu", (e, e, W - e, H - e), solid=True))
        out.append(zone("GND", netcode["GND"], "B.Cu", (e, e, W - e, H - e), solid=True))
    for net, layer, box, prio, solid in getattr(B, "extra_zones", []):
        out.append(zone(net, netcode[net], layer, box, prio=prio, clearance=zc, width=zc, solid=solid))
    out.append(getattr(B, "link_sexpr", ""))
    out.append(getattr(B, "fanout_sexpr", ""))
    out.append(getattr(B, "power_sexpr", ""))
    out.append(routes)
    out.append(")")
    open(path, "w").write("\n".join(out) + "\n")
    return netcode


def write_project(path_pro: str, name: str):
    import json
    R = RULES
    pro = {"board": {"design_settings": {
        "defaults": {"board_outline_line_width": 0.1, "copper_line_width": 0.2},
        "rules": {"min_clearance": R["clearance"], "min_track_width": R["min_track"], "min_via_diameter": R["min_via"],
                  "min_through_hole_diameter": R["min_drill"], "min_hole_clearance": R["hole_clearance"],
                  "min_copper_edge_clearance": R["edge_clearance"], "min_hole_to_hole": 0.25,
                  "min_via_annular_width": 0.1, "solder_mask_to_copper_clearance": 0.0},
        "rule_severities": {"silk_overlap": "ignore", "silk_over_copper": "ignore", "silk_edge_clearance": "ignore",
                            "lib_footprint_issues": "ignore", "lib_footprint_mismatch": "ignore",
                            "courtyards_overlap": "warning", "text_height": "ignore", "text_thickness": "ignore"},
        "track_widths": [0.0, R["track"], R["power_track"]], "via_dimensions": [{"diameter": 0.0, "drill": 0.0},
                                                                                  {"diameter": R["via"], "drill": R["drill"]}]}},
        "net_settings": {"classes": [
            {"name": "Default", "clearance": R["clearance"], "track_width": R["track"], "via_diameter": R["via"],
             "via_drill": R["drill"], "microvia_diameter": 0.3, "microvia_drill": 0.1, "diff_pair_width": 0.2,
             "diff_pair_gap": 0.25, "wire_width": 6, "bus_width": 12, "line_style": 0, "pcb_color": "rgba(0, 0, 0, 0.000)",
             "schematic_color": "rgba(0, 0, 0, 0.000)"},
            {"name": "Power", "clearance": R["clearance"], "track_width": R["power_track"], "via_diameter": R["via"],
             "via_drill": R["drill"], "microvia_diameter": 0.3, "microvia_drill": 0.1, "diff_pair_width": 0.2,
             "diff_pair_gap": 0.25, "wire_width": 6, "bus_width": 12, "line_style": 0, "pcb_color": "rgba(0, 0, 0, 0.000)",
             "schematic_color": "rgba(0, 0, 0, 0.000)"}],
            "meta": {"version": 3}, "net_colors": None,
            "netclass_assignments": None,
            "netclass_patterns": [{"netclass": "Power", "pattern": p} for p in POWER_NETS]},
        "meta": {"filename": name + ".kicad_pro", "version": 1}}
    json.dump(pro, open(path_pro, "w"), indent=2)


# ------------------------------------------------------------------ plane fanout
def _abs_pads(B: Board):
    out = []
    for i, part in enumerate(B.parts):
        x, y, rot = B.pos[i]
        for p in part.footprint.pads:
            px, py = rotate(p.x, p.y, rot, x, y)
            w, h = (p.h, p.w) if rot % 180 else (p.w, p.h)
            out.append(dict(i=i, pad=p, net=part.nets.get(p.num) if p.num else None, x=px, y=py, hw=w / 2, hh=h / 2,
                            cx=x, cy=y, kind=p.kind, round=p.shape == "circle" and p.w == p.h))
    return out


def _rect_dist(px, py, r):
    if r.get("round"):
        return max(math.hypot(px - r["x"], py - r["y"]) - r["hw"], 0.0)
    dx = max(abs(px - r["x"]) - r["hw"], 0.0)
    dy = max(abs(py - r["y"]) - r["hh"], 0.0)
    return math.hypot(dx, dy)


def _seg_rect_dist(x0, y0, x1, y1, r, n=12):
    return min(_rect_dist(x0 + (x1 - x0) * t / n, y0 + (y1 - y0) * t / n, r) for t in range(n + 1))


# propagation delay, ps per mm: microstrip on the outer layers, stripline inside (FR-4)
PS_PER_MM = {"F.Cu": 5.9, "B.Cu": 5.9}
PS_PER_MM_INNER = 6.85


def _ps(layer, mm):
    return PS_PER_MM.get(layer, PS_PER_MM_INNER) * mm


def link_route(B: Board, netcode: Dict[str, int], layer_h: str = "In2.Cu", layer_v: str = "In7.Cu",
               slot: float = 0.5) -> dict:
    """the chip-to-chip links, routed directly (before the fanout and the autorouter). Every link
    net joins two balls in the outer two columns of neighbouring dies.

    Every ball drops through a via next to it (outer column: just outside the package; inner
    column: between the two columns, half a pitch down) and the lane runs as stripline on In2.
    Neighbours in a row face each other, so those lanes are straight. At a row end the two dies sit
    one above the other, their link sides facing the turn channel: each lane runs out on In2, down
    (or up) on In7 and back on In2, so horizontal and vertical pieces are on different layers and
    any lane may turn at any distance. That freedom is used to give every lane of the hop the same
    delay: a lane with a short vertical run turns further out. The turn positions sit on a 0.5 mm
    slot grid, so what is left is under a few ps."""
    chip = B.spec.get("chip_name", "hardwire")
    allp = _abs_pads(B)
    count = {}
    for q in allp:
        if q["net"]:
            count[q["net"]] = count.get(q["net"], 0) + 1
    pads = [q for q in allp if B.parts[q["i"]].value == chip and q["net"]]
    planes = getattr(B, "planes", PLANES)
    by = {}
    for q in pads:
        by.setdefault(q["net"], []).append(q)
    tw = RULES["track"]
    out, vias, segs = [], [], []
    hops = {}
    for net, qs in by.items():
        if net in planes or len(qs) != 2 or qs[0]["i"] == qs[1]["i"] or count[net] != 2:
            continue
        hops.setdefault(tuple(sorted((qs[0]["i"], qs[1]["i"]))), []).append((net, qs[0], qs[1]))
    delay = {}

    def seg(x0, y0, x1, y1, layer, net):
        segs.append((x0, y0, x1, y1, layer, net))
        delay[net] = delay.get(net, 0.0) + _ps(layer, math.hypot(x1 - x0, y1 - y0))
        out.append(f'  (segment (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) (width {tw}) (layer "{layer}") '
                   f'(net {netcode[net]}) (tstamp {_u()}))')

    def via(x, y, net):
        vias.append((x, y, net))
        out.append(f'  (via (at {x:.4f} {y:.4f}) (size {FANOUT_VIA}) (drill {FANOUT_DRILL}) (layers "F.Cu" "B.Cu") '
                   f'(net {netcode[net]}) (tstamp {_u()}))')

    def side(q):                                   # +1 / -1: which way is out of the package
        return 1.0 if q["x"] > q["cx"] else -1.0

    def edge_ball(q, pt, off):
        return abs(abs(q["x"] - q["cx"]) - off) < 0.25 * pt

    def drop(q, pt, off, net):
        """F.Cu stub from the ball to its via; returns the via position (where In2 starts)"""
        if edge_ball(q, pt, off):
            vx, vy = q["x"] + side(q) * pt / 2, q["y"]
        else:
            vx, vy = q["x"] + side(q) * pt / 2, q["y"] + pt / 2
        seg(q["x"], q["y"], vx, vy, "F.Cu", net)
        via(vx, vy, net)
        return vx, vy
    n_straight = n_turn = 0
    skipped, skew = [], []
    for (ia, ib), nets in hops.items():
        fp = B.parts[ia].footprint
        pt = getattr(fp, "pitch", 1.0)
        off = max(abs(p.x) for p in fp.pads)
        if any(not (abs(abs(a["x"] - a["cx"]) - off) < 1.25 * pt and abs(abs(b["x"] - b["cx"]) - off) < 1.25 * pt)
               for _, a, b in nets):
            skipped += [n for n, _, _ in nets]
            continue
        straight = all(abs(a["y"] - b["y"]) < 1e-3 and side(a) != side(b) for _, a, b in nets)
        if straight:
            for net, a, b in nets:
                xa, ya = drop(a, pt, off, net)
                xb, yb = drop(b, pt, off, net)
                seg(xa, ya, xb, yb, layer_h, net)
                n_straight += 1
        elif all(side(a) == side(b) for _, a, b in nets):
            s = side(nets[0][1])
            edge = nets[0][1]["cx"] + s * off
            lanes = []
            for net, a, b in nets:
                xa, ya = drop(a, pt, off, net)
                xb, yb = drop(b, pt, off, net)
                lanes.append([net, xa, ya, xb, yb])
            vh, vv = _ps(layer_h, 1.0), _ps(layer_v, 1.0)
            # delay of a lane that turns at distance r beyond the package edge
            base = {ln[0]: delay[ln[0]] + vv * abs(ln[2] - ln[4]) for ln in lanes}

            def at(ln, r):
                return base[ln[0]] + vh * (abs(edge + s * r - ln[1]) + abs(edge + s * r - ln[3]))
            r0 = 1.5
            target = max(at(ln, r0) for ln in lanes)
            want = sorted(((target - at(ln, 0.0)) / (2 * vh), k) for k, ln in enumerate(lanes))
            taken = set()
            for r_ideal, k in want:
                m = max(0, int(round((r_ideal - r0) / slot)))
                while m in taken:
                    m += 1
                taken.add(m)
                net, xa, ya, xb, yb = lanes[k]
                xv = edge + s * (r0 + m * slot)
                seg(xa, ya, xv, ya, layer_h, net)
                via(xv, ya, net)
                seg(xv, ya, xv, yb, layer_v, net)
                via(xv, yb, net)
                seg(xv, yb, xb, yb, layer_h, net)
                n_turn += 1
        else:
            skipped += [n for n, _, _ in nets]
            continue
        d = [delay[n] for n, _, _ in nets]
        skew.append((round(max(d) - min(d), 1), "turn" if not straight else "straight"))
    B.link_skew = skew
    _check_link_geometry(vias, segs)
    # the supply core of every die (inside the link and host columns/rows): plane balls only
    B.blocks = []
    for i, part in enumerate(B.parts):
        if part.value == chip:
            fp = part.footprint
            pt = getattr(fp, "pitch", 1.0)
            off = max(abs(p.x) for p in fp.pads)
            x, y, _ = B.pos[i]
            h = off - 2 * pt + pt / 2
            B.blocks.append((x - h, y - h, x + h, y + h))
    B.link_sexpr = "\n".join(out)
    B.link_geom = (vias, segs)
    B.link_nets = sorted({n for nets in hops.values() for n, _, _ in nets} - set(skipped))
    st = [k for k, kind in skew if kind == "straight"]
    tu = [k for k, kind in skew if kind == "turn"]
    return dict(straight=n_straight, turns=n_turn, vias=len(vias), skipped=skipped,
                skew_ps_straight=max(st) if st else 0.0, skew_ps_turn=max(tu) if tu else 0.0)


def _check_link_geometry(vias, segs):
    """clearances among the link copper itself (KiCad's DRC checks everything again later)"""
    cl = RULES["clearance"]
    vr, hw = FANOUT_VIA / 2, RULES["track"] / 2
    C = 2.0
    gv, gs = {}, {}
    for v in vias:
        gv.setdefault((int(v[0] // C), int(v[1] // C)), []).append(v)
    for sg in segs:
        for cx in range(int(min(sg[0], sg[2]) // C), int(max(sg[0], sg[2]) // C) + 1):
            for cy in range(int(min(sg[1], sg[3]) // C), int(max(sg[1], sg[3]) // C) + 1):
                gs.setdefault((cx, cy), []).append(sg)
    bad = []
    for (x, y, n) in vias:
        for cx in (int(x // C) - 1, int(x // C), int(x // C) + 1):
            for cy in (int(y // C) - 1, int(y // C), int(y // C) + 1):
                for (x2, y2, n2) in gv.get((cx, cy), ()):
                    if n2 != n and math.hypot(x2 - x, y2 - y) < 2 * vr + cl - 1e-6:
                        bad.append(("via-via", n, n2, x, y))
                for sg in gs.get((cx, cy), ()):
                    if sg[5] != n and _pt_seg(x, y, *sg[:4]) < vr + hw + cl - 1e-6:
                        bad.append(("via-track", n, sg[5], x, y))
    for key, lst in gs.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if a[4] == b[4] and a[5] != b[5] and _seg_seg(a, b, 8) < 2 * hw + cl - 1e-6:
                    bad.append(("track-track", a[5], b[5], a[0], a[1]))
    if bad:
        raise RuntimeError(f"link routing breaks clearance in {len(bad)} places, e.g. {bad[:3]}")


def _pt_seg(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / L2))
    return math.hypot(px - x0 - t * dx, py - y0 - t * dy)


def _seg_seg(a, b, n=16):
    return min(min(_pt_seg(a[0] + (a[2] - a[0]) * t / n, a[1] + (a[3] - a[1]) * t / n, *b[:4]) for t in range(n + 1)),
               min(_pt_seg(b[0] + (b[2] - b[0]) * t / n, b[1] + (b[3] - b[1]) * t / n, *a[:4]) for t in range(n + 1)))


def fanout(B: Board, netcode: Dict[str, int]):
    """a via next to every SMD pad of a plane net (GND -> In1, +3V3 -> In2), with a short stub;
    exposed pads get a grid of vias inside the pad. The autorouter then only routes signals."""
    R = RULES
    pads = _abs_pads(B)
    W, H = B.size
    vr = FANOUT_VIA / 2
    vias, stubs, out = [], [], []
    tw = R["power_track"]
    cl = R["clearance"] + 0.02
    planes = getattr(B, "planes", PLANES)
    # spatial hash (3 mm cells) so big boards (tens of thousands of pads) stay fast
    CELL = 3.0
    grid_p, grid_v, grid_s = {}, {}, {}

    def cells(x0, y0, x1, y1):
        for gx in range(int(x0 // CELL), int(x1 // CELL) + 1):
            for gy in range(int(y0 // CELL), int(y1 // CELL) + 1):
                yield (gx, gy)

    def add(grid, item, x0, y0, x1, y1):
        for c in cells(x0, y0, x1, y1):
            grid.setdefault(c, []).append(item)

    def near(grid, x0, y0, x1, y1):
        seen = set()
        for c in cells(x0, y0, x1, y1):
            for it in grid.get(c, ()):
                if id(it) not in seen:
                    seen.add(id(it))
                    yield it
    for q in pads:
        add(grid_p, q, q["x"] - q["hw"], q["y"] - q["hh"], q["x"] + q["hw"], q["y"] + q["hh"])
    # wiring already in place (the chip-to-chip links): vias block every layer, F.Cu tracks block stubs
    grid_l = {}
    lvias, lsegs = getattr(B, "link_geom", ([], []))
    for (x, y, net) in lvias:
        add(grid_v, (x, y, net), x - vr, y - vr, x + vr, y + vr)
    for (x0, y0, x1, y1, layer, net) in lsegs:
        st = (x0, y0, x1, y1, net)
        add(grid_s, st, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if layer == "F.Cu":
            add(grid_l, st, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    eps = {}
    for q in pads:
        if q["hw"] > 1.0 and q["hh"] > 1.0 and q["net"]:
            eps.setdefault((q["i"], q["net"]), q)
    pitch_of = {i: getattr(part.footprint, "pitch", None) for i, part in enumerate(B.parts)}

    def new_via(x, y, net):
        v = (x, y, net)
        vias.append(v)
        add(grid_v, v, x - vr, y - vr, x + vr, y + vr)

    def new_stub(x0, y0, x1, y1, net):
        st = (x0, y0, x1, y1, net)
        stubs.append(st)
        add(grid_s, st, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def ok_via(vx, vy, net):
        if vx < vr + R["edge_clearance"] or vy < vr + R["edge_clearance"] or vx > W - vr - R["edge_clearance"] \
                or vy > H - vr - R["edge_clearance"]:
            return False
        m = 1.0
        for q in near(grid_p, vx - m, vy - m, vx + m, vy + m):
            if q["net"] == net and q["kind"] == "smd":
                continue
            lim = cl + vr if q["kind"] == "smd" else 0.35 + vr
            if _rect_dist(vx, vy, q) < lim:
                return False
        for (ux, uy, un) in near(grid_v, vx - m, vy - m, vx + m, vy + m):
            if math.hypot(vx - ux, vy - uy) < FANOUT_VIA + max(cl, 0.25):
                return False
        for (x0, y0, x1, y1, sn) in near(grid_s, vx - m, vy - m, vx + m, vy + m):
            if sn != net and _seg_rect_dist(x0, y0, x1, y1, dict(x=vx, y=vy, hw=0, hh=0)) < cl + vr + tw / 2:
                return False
        return True

    def ok_stub(x0, y0, x1, y1, net, own):
        m = 1.0
        bx0, by0, bx1, by1 = min(x0, x1) - m, min(y0, y1) - m, max(x0, x1) + m, max(y0, y1) + m
        for q in near(grid_p, bx0, by0, bx1, by1):
            if q is own or (q["net"] == net):
                continue
            if _seg_rect_dist(x0, y0, x1, y1, q) < cl + tw / 2:
                return False
        for (ux, uy, un) in near(grid_v, bx0, by0, bx1, by1):
            if un != net and _seg_rect_dist(x0, y0, x1, y1, dict(x=ux, y=uy, hw=vr, hh=vr)) < cl + tw / 2:
                return False
        for sg in near(grid_l, bx0, by0, bx1, by1):
            if sg[4] != net and _seg_seg((x0, y0, x1, y1), sg) < cl + tw / 2 + RULES["track"] / 2:
                return False
        return True

    n_via = n_fail = 0
    failed = []
    for q in sorted(pads, key=lambda q: (q["hw"] < 1.0, q["net"] == "GND", -(q["hw"] * q["hh"]))):
        net = q["net"]
        if net not in planes or q["kind"] != "smd":
            continue
        code = netcode[net]
        if q["hw"] > 1.0 and q["hh"] > 1.0:                       # exposed pad: vias in the pad
            k = max(1, int(min(q["hw"], q["hh"]) * 2 / 1.2))
            for a in range(k):
                for b in range(k):
                    vx = q["x"] - q["hw"] + (2 * q["hw"]) * (a + 0.5) / k
                    vy = q["y"] - q["hh"] + (2 * q["hh"]) * (b + 0.5) / k
                    new_via(vx, vy, net)
                    out.append(f'  (via (at {vx:.4f} {vy:.4f}) (size {FANOUT_VIA}) (drill {FANOUT_DRILL}) (layers "F.Cu" "B.Cu") '
                               f'(net {code}) (tstamp {_u()}))')
                    n_via += 1
            continue
        # a ball of a BGA: the classic dogbone, a via in the middle of the four neighbouring balls
        pt = pitch_of.get(q["i"])
        if pt and q["pad"].shape == "circle":
            done = False
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                vx, vy = round((q["x"] + sx * pt / 2) / 0.005) * 0.005, round((q["y"] + sy * pt / 2) / 0.005) * 0.005
                if ok_via(vx, vy, net) and ok_stub(q["x"], q["y"], vx, vy, net, q):
                    new_via(vx, vy, net)
                    new_stub(q["x"], q["y"], vx, vy, net)
                    out.append(f'  (segment (start {q["x"]:.4f} {q["y"]:.4f}) (end {vx:.4f} {vy:.4f}) (width {tw}) '
                               f'(layer "F.Cu") (net {code}) (tstamp {_u()}))')
                    out.append(f'  (via (at {vx:.4f} {vy:.4f}) (size {FANOUT_VIA}) (drill {FANOUT_DRILL}) (layers "F.Cu" "B.Cu") '
                               f'(net {code}) (tstamp {_u()}))')
                    n_via += 1
                    done = True
                    break
            if done:
                continue
        # a ground pin of a part with a grounded exposed pad: short stub straight in, keeping the
        # outside of the pin row free for the supply and signal pins next to it
        e = eps.get((q["i"], net))
        if e is not None:
            tx = min(max(q["x"], e["x"] - e["hw"] + 0.15), e["x"] + e["hw"] - 0.15)
            ty = min(max(q["y"], e["y"] - e["hh"] + 0.15), e["y"] + e["hh"] - 0.15)
            if (abs(tx - q["x"]) < 1e-6 or abs(ty - q["y"]) < 1e-6) and ok_stub(q["x"], q["y"], tx, ty, net, q):
                new_stub(q["x"], q["y"], tx, ty, net)
                out.append(f'  (segment (start {q["x"]:.4f} {q["y"]:.4f}) (end {tx:.4f} {ty:.4f}) (width {tw}) '
                           f'(layer "F.Cu") (net {code}) (tstamp {_u()}))')
                continue
        # preferred direction: along the pad's long axis, away from the part centre
        dx, dy = q["x"] - q["cx"], q["y"] - q["cy"]
        if q["hw"] >= q["hh"]:
            dirs = [(math.copysign(1, dx or 1), 0)]
        else:
            dirs = [(0, math.copysign(1, dy or 1))]
        dirs += [(-dirs[0][0], -dirs[0][1]), (dirs[0][1], dirs[0][0]), (-dirs[0][1], -dirs[0][0])]
        placed = False
        for ex in (0.0, 0.25, 0.5, 0.8, 1.2, 1.7, 2.3, 3.0, 4.0, 5.0):
            for ux, uy in dirs:
                for lat in (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.3, -1.3):
                    reach = (q["hw"] if ux else q["hh"]) + vr + cl + ex
                    vx = q["x"] + ux * reach + (uy * lat if uy else 0) * 0 + (lat if uy else 0)
                    vy = q["y"] + uy * reach + (lat if ux else 0)
                    vx, vy = round(vx / 0.025) * 0.025, round(vy / 0.025) * 0.025
                    if ok_via(vx, vy, net) and ok_stub(q["x"], q["y"], vx, vy, net, q):
                        new_via(vx, vy, net)
                        new_stub(q["x"], q["y"], vx, vy, net)
                        out.append(f'  (segment (start {q["x"]:.4f} {q["y"]:.4f}) (end {vx:.4f} {vy:.4f}) (width {tw}) '
                                   f'(layer "F.Cu") (net {code}) (tstamp {_u()}))')
                        out.append(f'  (via (at {vx:.4f} {vy:.4f}) (size {FANOUT_VIA}) (drill {FANOUT_DRILL}) (layers "F.Cu" "B.Cu") '
                                   f'(net {code}) (tstamp {_u()}))')
                        n_via += 1
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if not placed:
            # fall back to a straight stub onto a nearby copper shape of the same net that already
            # reaches the plane (a fanned-out pad, a via, or a QFN's exposed pad)
            m = 4.0
            tg = [(math.hypot(r["x"] - q["x"], r["y"] - q["y"]), r["x"], r["y"])
                  for r in near(grid_p, q["x"] - m, q["y"] - m, q["x"] + m, q["y"] + m)
                  if r is not q and r["net"] == net and r["kind"] == "smd"]
            tg += [(math.hypot(ux - q["x"], uy - q["y"]), ux, uy)
                   for ux, uy, un in near(grid_v, q["x"] - m, q["y"] - m, q["x"] + m, q["y"] + m) if un == net]
            for d, tx, ty in sorted(tg):
                if d > 4.0:
                    break
                if ok_stub(q["x"], q["y"], tx, ty, net, q):
                    new_stub(q["x"], q["y"], tx, ty, net)
                    out.append(f'  (segment (start {q["x"]:.4f} {q["y"]:.4f}) (end {tx:.4f} {ty:.4f}) (width {tw}) '
                               f'(layer "F.Cu") (net {code}) (tstamp {_u()}))')
                    placed = True
                    break
        if not placed:
            n_fail += 1
            failed.append(f"{B.parts[q['i']].refdes}.{q['pad'].num}")
    B.fanout_sexpr = "\n".join(out)
    B.fanout_failed = failed
    B.fanout_geom = (list(vias), list(stubs))
    return dict(vias=n_via, failed=failed)


# ------------------------------------------------------------------ one board for a big system
def place_big(B: Board) -> Tuple[float, float]:
    """snake grid: 8 dies per row, odd rows turned 180 degrees so every link out faces the next
    die's link in; the core regulator sits on the far side of each die from the next row; the
    host bridge and 12 V entry fill a column on the left; link channels between dies and at the
    row turns are kept free of parts."""
    n = B.spec["dies"]
    per = min(8, n)
    rows = -(-n // per)
    chip_fp = next(p.footprint for p in B.parts if p.value == B.spec.get("chip_name", "hardwire"))
    cs = chip_fp.body[0]
    gap_x, host_w, turn = 14.0, 72.0, 38.0
    pitch_x = cs + gap_x
    pitch_y = cs + 13.5 + 20.0
    W = host_w + turn + per * pitch_x - gap_x + turn
    H = max(12.0 + rows * pitch_y, 150.0)              # the host column needs ~150 mm
    P = Placer(W, H)
    pos = {}

    def fix(i, x, y, r=0):
        P.put(B.parts[i].footprint, x, y, r, force=True)
        pos[i] = (x, y, r)
    for i, (x, y) in zip(B.groups["holes"], [(4, 4), (W - 4, 4), (4, H - 4), (W - 4, H - 4)]):
        fix(i, x, y)
    centres = []
    for k in range(n):
        r, c = divmod(k, per)
        col = c if r % 2 == 0 else per - 1 - c
        x = host_w + turn + cs / 2 + col * pitch_x
        y = 8.0 + r * pitch_y + (13.5 + 8.0 if r % 2 == 0 else 0) + cs / 2
        rot = 0 if r % 2 == 0 else 180
        # balls on the router's 0.2 mm grid
        x, y = round(x / 0.2) * 0.2, round(y / 0.2) * 0.2
        g = B.groups[f"die{k}"]
        u = next(i for i in g if B.parts[i].value == B.spec.get("chip_name", "hardwire"))
        pol = next(i for i in g if B.parts[i].value.startswith("POL"))
        fix(u, x, y, rot)
        py = y - cs / 2 - 10.5 if r % 2 == 0 else y + cs / 2 + 10.5
        fix(pol, x, py, rot)
        centres.append((x, y, r))
    # keep the link channels free: between neighbours in a row, and the turn at each row end
    for k in range(n - 1):
        (x0, y0, r0), (x1, y1, r1) = centres[k], centres[k + 1]
        if r0 == r1:
            P.boxes.append((min(x0, x1) + cs / 2 + 0.3, y0 - cs / 2, max(x0, x1) - cs / 2 - 0.3, y0 + cs / 2))
        else:
            right = x0 > W / 2
            xa = x0 + cs / 2 + 0.3 if right else x0 - cs / 2 - turn + 1.0
            P.boxes.append((xa, y0 - cs / 2, xa + turn - 1.3, y1 + cs / 2))
    # host column: EPS inputs at the left edge, then 3.3 V, USB, RP2040, flash, shift registers
    pw = B.groups["power"]
    eps = [i for i in pw if B.parts[i].value == "EPS12V"]
    for j, i in enumerate(eps):
        fix(i, 8.0, 30.0 + j * 24.0, 90)
    r78 = next(i for i in pw if B.parts[i].value.startswith("R-78"))
    fix(r78, 28.0, 30.0, 0)
    mg = B.groups["mcu"]
    first = lambda v: next(i for i in mg if B.parts[i].value == v)
    if any(B.parts[i].value == "Pico" for i in mg):
        fix(first("Pico"), 40.0, H - 27.5, 180)          # its USB socket at the bottom edge
    else:
        fix(first("USB-C"), 30.0, H - 3.75, 0)
        fix(first("RP2040"), 40.0, H - 40.0, 0)
        e = Placer.extent(B.parts[first("RP2040")].footprint, 0)
        P.boxes.append((40.0 + e[0] - 2.2, H - 40.0 + e[1] - 2.2, 40.0 + e[2] + 2.2, H - 40.0 + e[3] + 2.2))
        fix(first("W25Q16JV"), 22.0, H - 40.0, 0)
        fix(first("SWD"), 58.0, H - 8.0, 90)
    for j, i in enumerate(i for i in mg if B.parts[i].value == "74HC595"):
        # register j drives the chip selects of die row j: put it at the west end of that row
        fix(i, host_w - 10.0, round(centres[min(8 * j, n - 1)][1] / 0.2) * 0.2, 180)   # outputs face the dies
    rest = [i for i in range(len(B.parts)) if i not in pos]
    rest.sort(key=lambda i: (0 if B.parts[i].ref == "C" else 1, i))
    for i in rest:
        a = B.anchors.get(i)
        if a and a[0] in pos:
            ai, an = a
            ax, ay, ar = pos[ai]
            px, py = pad_xy(B.parts[ai].footprint, an, ax, ay, ar)
            dx, dy = px - ax, py - ay
            d = math.hypot(dx, dy) or 1.0
            fine = min(min(p.w, p.h) for p in B.parts[ai].footprint.pads) < 0.3
            # fine-pitch parts keep a ring free for their pins' escape routes
            ex = max(Placer.extent(B.parts[ai].footprint, ar)[2:]) + (3.0 if fine else 1.5)
            tx, ty = ax + dx / d * ex, ay + dy / d * ex
        else:
            tx, ty = 40.0, H / 2
        pos[i] = P.near(B.parts[i].footprint, tx, ty, rmax=40.0)
    B.pos, B.size = pos, (W, H)
    # supply planes: ground everywhere, 12 V and 3.3 V everywhere, one core island per die (die +
    # its regulator), on their own layers
    e = 0.5
    B.zones = [("GND", "In1.Cu", (e, e, W - e, H - e)), ("GND", "In3.Cu", (e, e, W - e, H - e)),
               ("GND", "In6.Cu", (e, e, W - e, H - e)), ("+12V", "In5.Cu", (e, e, W - e, H - e)),
               ("+3V3", "In8.Cu", (e, e, W - e, H - e))]
    # core islands: the die, its regulator and every core-supply cap, with a margin
    vpads = {}
    for q in _abs_pads(B):
        if q["net"] and q["net"].startswith("VCORE"):
            vpads.setdefault(q["net"], []).append(q)
    boxes = []
    for k, (x, y, r) in enumerate(centres):
        qs = vpads.get(f"VCORE{k}", [])
        m = 3.0
        x0 = min([x - cs / 2 - 1.0] + [q["x"] - q["hw"] - m for q in qs])
        x1 = max([x + cs / 2 + 1.0] + [q["x"] + q["hw"] + m for q in qs])
        y0 = min([y - cs / 2 - 1.0] + [q["y"] - q["hh"] - m for q in qs])
        y1 = max([y + cs / 2 + 1.0] + [q["y"] + q["hh"] + m for q in qs])
        box = (round(max(x0, e), 2), round(max(y0, e), 2), round(min(x1, W - e), 2), round(min(y1, H - e), 2))
        boxes.append(list(box))
    # neighbouring islands that would overlap (two regulators back to back between rows) are
    # split half way along the axis where they overlap least
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            A, Bx = boxes[a], boxes[b]
            ox = min(A[2], Bx[2]) - max(A[0], Bx[0]) + 0.5
            oy = min(A[3], Bx[3]) - max(A[1], Bx[1]) + 0.5
            if ox <= 0 or oy <= 0:
                continue
            if oy <= ox:
                lo, hi = (A, Bx) if A[1] < Bx[1] else (Bx, A)
                mid = (lo[3] + hi[1]) / 2
                lo[3], hi[1] = round(mid - 0.25, 2), round(mid + 0.25, 2)
            else:
                lo, hi = (A, Bx) if A[0] < Bx[0] else (Bx, A)
                mid = (lo[2] + hi[0]) / 2
                lo[2], hi[0] = round(mid - 0.25, 2), round(mid + 0.25, 2)
    for k, box in enumerate(boxes):
        B.zones.append((f"VCORE{k}", "In4.Cu", tuple(box)))
    return W, H
