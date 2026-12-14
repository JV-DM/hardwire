"""The board compiler: circuit -> placed board -> autorouted board -> checked fab files.

    hardwire board LAYOUT_DIR_OR_SPEC.json -o OUT [--dies N]

  1. design   the circuit for N dies (hardwire.board.design)
  2. place    fixed spots for the big parts, small parts next to the pins they serve
  3. files    KiCad project: .kicad_pro (rules, net classes), .kicad_pcb, .kicad_sch
  4. route    Specctra DSN from KiCad, Freerouting (FREEROUTING_JAR), session imported back
  5. pour     ground pours on the outer layers, every zone filled
  6. check    KiCad DRC (clearances, unconnected pads, courtyards) and schematic netlist = PCB netlist
  7. fab      Gerbers + drill files, pick-and-place, bill of materials, schematic PDF, renders

KiCad 7 (kicad-cli and its pcbnew Python module, run with the system python3) and Java 21 for
Freerouting 2.x are needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from typing import Dict, List

from . import design as D, pcb as PCB, sch as SCH

KICAD_PY = os.environ.get("KICAD_PYTHON", "/usr/bin/python3")


def _log(m):
    print(f"[hardwire board] {m}", flush=True)


def _pcbnew(script: str, cwd: str, timeout=4 * 3600) -> str:      # zone fill + DRC of a 32-die board: ~40 min
    """run a snippet with KiCad's pcbnew module (it lives in the system python)"""
    r = subprocess.run([KICAD_PY, "-c", "import pcbnew\n" + script], cwd=cwd, capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("pcbnew script failed:\n" + r.stderr[-3000:])
    return r.stdout


# ------------------------------------------------------------------ Specctra session import
def _sexp(text: str):
    tok = re.findall(r'\(|\)|"[^"]*"|[^\s()]+', text)
    stack, cur = [], []
    for t in tok:
        if t == "(":
            stack.append(cur)
            cur = []
        elif t == ")":
            done = cur
            cur = stack.pop()
            cur.append(done)
        else:
            cur.append(t.strip('"'))
    return cur[0]


def _find(node, key):
    for c in node:
        if isinstance(c, list) and c and c[0] == key:
            yield c


def ses_to_kicad(ses_path: str, netcode: Dict[str, int]) -> (str, dict):
    """wires and vias of a Freerouting session as KiCad segments and vias"""
    root = _sexp(open(ses_path).read())
    routes = next(_find(root, "routes"))
    res = next(_find(routes, "resolution"), ["resolution", "um", "10"])
    scale = {"um": 1e-3, "mm": 1.0, "mil": 0.0254, "inch": 25.4}[res[1]] / float(res[2])
    xy = lambda x, y: (float(x) * scale, -float(y) * scale)
    out, n_seg, n_via = [], 0, 0
    lib = next(_find(routes, "library_out"), [])
    vsize = {}
    for ps in _find(lib, "padstack"):
        name = ps[1]
        m = re.search(r"(\d+):(\d+)_um", name)
        if m:
            vsize[name] = (int(m.group(1)) / 1000, int(m.group(2)) / 1000)
    for net in _find(next(_find(routes, "network_out")), "net"):
        name = net[1]
        code = netcode.get(name)
        if code is None:
            continue
        for w in _find(net, "wire"):
            for path in _find(w, "path"):
                layer, width = path[1], float(path[2]) * scale
                pts = [xy(path[i], path[i + 1]) for i in range(3, len(path) - 1, 2) if not isinstance(path[i], list)]
                for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                    out.append(f'  (segment (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) (width {width:.4f}) '
                               f'(layer "{layer}") (net {code}) (tstamp {uuid.uuid4()}))')
                    n_seg += 1
        for v in _find(net, "via"):
            size, drill = vsize.get(v[1], (PCB.RULES["via"], PCB.RULES["drill"]))
            x, y = xy(v[2], v[3])
            out.append(f'  (via (at {x:.4f} {y:.4f}) (size {size}) (drill {drill}) (layers "F.Cu" "B.Cu") '
                       f'(net {code}) (tstamp {uuid.uuid4()}))')
            n_via += 1
    return "\n".join(out), dict(segments=n_seg, vias=n_via)


def dsn_exclude_planes(text: str, planes, layers=("F.Cu", "B.Cu"), blocks=()) -> str:
    """plane nets are already finished by the fanout (pad -> stub -> via -> plane): take them out of
    the autorouter's job; their stubs and vias stay in its way as keepouts"""
    keep = []
    # inside a BGA's supply core every ball is a plane ball: one keepout per layer for the whole
    # block instead of thousands of via-sized ones (the autorouter slows down with each obstacle)
    bl = [(x0 * 1000, -y1 * 1000, x1 * 1000, -y0 * 1000) for (x0, y0, x1, y1) in blocks]

    def inside(x, y):
        return any(a <= x <= c and b <= y <= d for a, b, c, d in bl)
    for a, b, c, d in bl:
        for lay in layers:
            keep.append(f"    (keepout \"\" (rect {lay} {a:.1f} {b:.1f} {c:.1f} {d:.1f}))")
    for net in planes:
        q = re.escape(net)
        text = re.sub(r"\n\s*\(net " + q + r"\b\s*\(pins[^)]*\)\s*\)", "", text)
        text = re.sub(r"\(class .*?\(circuit", lambda m: re.sub(r"(?<=\s)" + q + r"(?=[\s)])", "", m.group(0)),
                      text, flags=re.S)
        for m in re.finditer(r"\(wire \(path (\S+) (\S+)\s+([-\d. ]+)\)\(net " + q + r"\)\(type route\)\)", text):
            v = [float(t) for t in m.group(3).split()]
            hw = float(m.group(2)) / 2
            for (x0, y0, x1, y1) in zip(v[0::2], v[1::2], v[2::2], v[3::2]):
                if inside(x0, y0) and inside(x1, y1):
                    continue
                L = math.hypot(x1 - x0, y1 - y0) or 1.0
                nx, ny = -(y1 - y0) / L * hw, (x1 - x0) / L * hw
                ex, ey = (x1 - x0) / L * hw, (y1 - y0) / L * hw
                pts = [(x0 - ex + nx, y0 - ey + ny), (x1 + ex + nx, y1 + ey + ny),
                       (x1 + ex - nx, y1 + ey - ny), (x0 - ex - nx, y0 - ey - ny)]
                keep.append(f"    (keepout \"\" (polygon {m.group(1)} 0 " + " ".join(f"{a:.1f} {b:.1f}" for a, b in pts) + "))")
        for m in re.finditer(r"\(via \S+\s+([-\d.]+) ([-\d.]+)\s*\(net " + q + r"\)[^\n]*\)", text):
            if inside(float(m.group(1)), float(m.group(2))):
                continue
            for lay in layers:
                keep.append(f"    (keepout \"\" (circle {lay} {PCB.FANOUT_VIA * 1000:.0f} {m.group(1)} {m.group(2)}))")
        text = re.sub(r"\n\s*\(wire [^\n]*\(net " + q + r"\)[^\n]*", "", text)
        text = re.sub(r"\n\s*\(via [^\n]*\(net " + q + r"\)[^\n]*", "", text)
    # a few microns of margin: Freerouting rounds its geometry, KiCad's DRC does not
    text = re.sub(r"\(clearance ([\d.]+)", lambda m: f"(clearance {float(m.group(1)) + 4:.1f}", text)
    i = text.index("\n    (via ", text.index("  (structure"))      # after the layers are declared
    return text[:i] + "\n" + "\n".join(keep) + text[i:]


# ------------------------------------------------------------------ steps
def route(out: str, name: str, B, jar: str, passes: int, timeout: int, rounds: int = 3, fresh: bool = True) -> dict:
    """autoroute; while KiCad still finds unconnected pads, route again from the routed board
    (Freerouting keeps the existing wiring and works on what is left)"""
    st = route_once(out, name, B, jar, passes, timeout, fresh=fresh)
    pcbf = os.path.join(out, name + ".kicad_pcb")
    rpt = os.path.join(out, name + "_drc.rpt")
    for r in range(1, rounds):
        _pcbnew(f"PCB = {pcbf!r}\nRPT = {rpt!r}\n" + FILL_AND_CHECK, out)
        left = drc_summary(rpt)["unconnected"]
        st[f"unconnected_after_round_{r}"] = left
        if not left:
            break
        _log(f"route: {left} unconnected after round {r}, routing again")
        nxt = route_once(out, name, B, jar, passes, timeout, fresh=False)
        st["segments"], st["vias"] = nxt["segments"], nxt["vias"]
        st["seconds"] += nxt["seconds"]
    return st


def route_once(out: str, name: str, B, jar: str, passes: int, timeout: int, fresh: bool) -> dict:
    # Freerouting spends most of its time on the route optimisation after routing; on a big board
    # one optimisation pass is enough (-oit: stop once a pass improves less than this many percent)
    extra = ["-oit", "100"] if getattr(B, "big", False) else []
    pcbf = os.path.join(out, name + ".kicad_pcb")
    # the board as the autorouter must see it: no outer ground pours (they would read as planes)
    PCB.write_pcb(B, pcbf, "" if fresh else getattr(B, "routes", ""))
    _pcbnew(f"b = pcbnew.LoadBoard({pcbf!r})\nassert pcbnew.ExportSpecctraDSN(b, {os.path.join(out, name + '.dsn')!r})", out)
    dsn = os.path.join(out, name + ".dsn")
    sig = [l for l, k in getattr(B, "stack", PCB.STACK4) if k == "signal"]
    done = list(getattr(B, "planes", PCB.PLANES)) + list(getattr(B, "link_nets", [])) + list(getattr(B, "grid_done", []))
    text = dsn_exclude_planes(open(dsn).read(), done, sig, getattr(B, "blocks", ()))
    open(dsn, "w").write(text)
    ses = os.path.join(out, name + ".ses")
    if os.path.exists(ses):
        os.remove(ses)
    t0 = time.time()
    with open(os.path.join(out, "freerouting.log"), "w") as lg:
        # Freerouting 1.x honours -mp (pass limit) but needs a display: run it under Xvfb when present
        if shutil.which("xvfb-run") and re.search(r"freerouting-1\.", os.path.basename(jar)):
            cmd = ["xvfb-run", "-a", "java", "-Xmx2g", "-jar", jar, "-de", name + ".dsn", "-do", name + ".ses",
                   "-mp", str(passes)] + extra
        else:
            cmd = ["java", "-Xmx2g", "-jar", jar, "--gui.enabled=false", "-de", name + ".dsn", "-do", name + ".ses",
                   "-mp", str(passes)] + extra
        subprocess.run(cmd, cwd=out, stdout=lg, stderr=subprocess.STDOUT, timeout=timeout)
    if not os.path.exists(ses):
        raise RuntimeError("Freerouting produced no session (see freerouting.log)")
    netcode = {n: i + 1 for i, n in enumerate(B.nets())}
    routes, st = ses_to_kicad(ses, netcode)
    if getattr(B, "pre_routes", ""):
        routes = B.pre_routes + "\n" + routes
    B.routes = routes
    st["seconds"] = round(time.time() - t0)
    log = open(os.path.join(out, "freerouting.log")).read()
    m = re.findall(r"\((\d+) unrouted\)", log)
    st["unrouted_reported"] = int(m[-1]) if m else None
    PCB.write_pcb(B, pcbf, routes, outer_gnd=True)
    return st


FILL_AND_CHECK = r"""
import json, re
b = pcbnew.LoadBoard(PCB)
f = pcbnew.ZONE_FILLER(b)
f.Fill(b.Zones())
pcbnew.SaveBoard(PCB, b)
b = pcbnew.LoadBoard(PCB)
pcbnew.WriteDRCReport(b, RPT, pcbnew.EDA_UNITS_MILLIMETRES, True)
tracks = [t for t in b.GetTracks()]
print(json.dumps(dict(tracks=sum(1 for t in tracks if t.GetClass() == "PCB_TRACK"),
                      vias=sum(1 for t in tracks if t.GetClass() == "PCB_VIA"),
                      footprints=len(b.GetFootprints()), nets=b.GetNetCount())))
"""


def drc_summary(rpt: str) -> dict:
    t = open(rpt).read()
    viol = re.findall(r"^\[(\w+)\]: (.*)$", t, re.M)
    sev = re.findall(r"; (error|warning)", t)
    m = re.search(r"\*\* Found (\d+) DRC violations \*\*", t)
    u = re.search(r"\*\* Found (\d+) unconnected pads \*\*", t)
    kinds = {}
    for k, _ in viol:
        kinds[k] = kinds.get(k, 0) + 1
    return dict(violations=int(m.group(1)) if m else None, unconnected=int(u.group(1)) if u else None,
                errors=sev.count("error"), warnings=sev.count("warning"), kinds=kinds)


def netlist_parity(out: str, name: str, B) -> dict:
    """the schematic's netlist (exported by KiCad) must connect exactly the pads the board connects"""
    net = os.path.join(out, name + "_sch.net")
    subprocess.run(["kicad-cli", "sch", "export", "netlist", "-o", net, os.path.join(out, name + ".kicad_sch")],
                   capture_output=True, text=True, check=True)
    t = open(net).read()
    sch = {}
    for m in re.finditer(r'\(net \(code "\d+"\) \(name "([^"]*)"\)(.*?)\)\s*(?=\(net |\)\s*\)\s*$)', t, re.S):
        nm = m.group(1).lstrip("/")
        for r, p in re.findall(r'\(node \(ref "([^"]+)"\) \(pin "([^"]+)"', m.group(2)):
            sch[(r, p)] = nm
    brd = {}
    for part in B.parts:
        for pad, n in part.nets.items():
            if n:
                brd[(part.refdes, pad)] = n
    # the schematic names unconnected-pin nets "unconnected-(...)": compare connected pins only
    sch = {k: v for k, v in sch.items() if not v.startswith("unconnected")}
    diff = [k for k in set(sch) | set(brd) if sch.get(k) != brd.get(k)]
    return dict(pins_checked=len(brd), mismatches=len(diff), examples=diff[:5])


def fab(out: str, name: str, B) -> dict:
    pcbf = os.path.join(out, name + ".kicad_pcb")
    g = os.path.join(out, "fab", "gerbers")
    os.makedirs(g, exist_ok=True)
    run = lambda *a: subprocess.run(["kicad-cli", *a], capture_output=True, text=True, check=True)
    cu = ",".join(n for n, _ in getattr(B, "stack", PCB.STACK4))
    run("pcb", "export", "gerbers", "-o", g + "/", "-l", cu + ",F.Mask,B.Mask,F.Paste,F.SilkS,B.SilkS,Edge.Cuts", pcbf)
    run("pcb", "export", "drill", "-o", g + "/", "--format", "excellon", "--generate-map", "--map-format", "pdf", pcbf)
    run("pcb", "export", "pos", "-o", os.path.join(out, "fab", name + "_pos.csv"), "--format", "csv", "--units", "mm",
        "--use-drill-file-origin", pcbf)
    run("sch", "export", "pdf", "-o", os.path.join(out, name + "_schematic.pdf"), os.path.join(out, name + ".kicad_sch"))
    # bill of materials, grouped by value + footprint
    rows = {}
    for p in B.parts:
        if p.ref == "H":
            continue
        k = (p.value, p.footprint.name, p.mpn)
        rows.setdefault(k, []).append(p.refdes)
    with open(os.path.join(out, "fab", name + "_bom.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["References", "Qty", "Value", "Footprint", "MPN", "Description"])
        for (v, fp, mpn), refs in sorted(rows.items(), key=lambda kv: kv[1][0]):
            desc = next(p.desc for p in B.parts if p.refdes == refs[0])
            w.writerow([" ".join(refs), len(refs), v, fp, mpn, desc])
    zf = shutil.make_archive(os.path.join(out, "fab", name + "_gerbers"), "zip", g)
    return dict(gerber_zip=zf, files=sorted(os.listdir(g)), bom_lines=len(rows))


def render(out: str, name: str) -> List[str]:
    pcbf = os.path.join(out, name + ".kicad_pcb")
    pngs = []
    for tag, layers in (("top", "F.Cu,F.SilkS,F.Mask,Edge.Cuts"), ("bottom", "B.Cu,B.SilkS,Edge.Cuts"),
                        ("inner", "In1.Cu,In2.Cu,Edge.Cuts")):
        svg = os.path.join(out, f"{name}_{tag}.svg")
        subprocess.run(["kicad-cli", "pcb", "export", "svg", "-l", layers, "--page-size-mode", "2",
                        "--exclude-drawing-sheet", "-o", svg, pcbf], capture_output=True, text=True, check=True)
        try:
            import cairosvg
            png = svg[:-4] + ".png"
            cairosvg.svg2png(url=svg, write_to=png, output_width=1800, background_color="white")
            pngs.append(png)
        except Exception:
            pngs.append(svg)
    return pngs


def firmware(out: str, B) -> str:
    """the RP2040 firmware for this board: main.py plus the board's pin configuration"""
    d = os.path.join(out, "firmware")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "firmware", "main.py"), d)
    n = B.spec["dies"]
    cs = "595" if getattr(B, "big", False) else "gpio"
    open(os.path.join(d, "board_config.py"), "w").write(
        f"# generated by hardwire board for {B.name}\nDIES = {n}\nCS = {cs!r}   # chip selects: GPIO6+k, or 74HC595 "
        f"chain on GPIO6 (data) / GPIO7 (shift) / GPIO8 (latch)\nIRQ_PIN = {14 if cs == '595' else 14 + n - 1}"
        f"   # done interrupt of the last die\n"
        f"PLL_MULT = {B.spec.get('pll_mult', 0)}   # core clock = reference x PLL_MULT (0: no PLL on the dies)\n")
    return d


def spec_from_plan(model: str, node: str = "n3", wbits: int = 2, context: int = 4096, lanes: int = 64) -> dict:
    """board spec for a whole multi-chip plan (`hardwire plan`): every die on one board"""
    from ..llm import multichip as M
    s = M.load_shape(model, context)
    pl = M.plan(s, node=node, wbits=wbits)
    t = pl.totals
    n = t["dies"]
    die_mm2 = max(d.area.get("total_mm2", 0) for d in pl.dies) if pl.dies and pl.dies[0].area else t["silicon_mm2"] / n
    clk = M.NODES[node]["clock_mhz"]
    fb = s.dim * 32 + 110                                   # residual (24 b) + activation (8 b) per dim + header
    hop = -(-fb // lanes) / (clk * 1e6) + 30e-9
    tps = t["tokens_per_s_one_user"]
    Lb = M.LINKS["board"]
    plan_hop = Lb["latency_ns"] * 1e-9 + fb / (Lb["gbps"] * 1e9)     # what the plan assumed per hop
    return dict(name=f"{model}_{node}", big=True, dies=n, lanes=lanes, chip_w=t["power_w_busy"] / n,
                core_v=0.75 if node not in ("ihp130",) else 1.2, clock_mhz=100.0, die_mm=die_mm2 ** 0.5,
                model=model, node=node, plan_tokens_per_s=tps, link_hop_us=hop * 1e6,
                link_frame_bits=fb, chip_clock_mhz=clk, plan_link_hop_us=plan_hop * 1e6,
                pll_mult=int(round(clk / 100.0)),
                est_tokens_per_s=1.0 / (1.0 / tps + (n - 1) * (hop - plan_hop)))


def spec_from_layout(layout_dir: str, dies: int) -> dict:
    """board spec from a `hardwire layout` run: pad ring, die size, core current"""
    rep = json.load(open(os.path.join(layout_dir, "reports", "layout.json")))
    w, h = rep["floorplan"]["die_um"]
    amps = 0.2
    pw = os.path.join(layout_dir, "reports", "power_typ.rpt")
    if os.path.exists(pw):
        m = re.search(r"^Total\s+\S+\s+\S+\s+\S+\s+([\d.eE+-]+)", open(pw).read(), re.M)
        if m:
            amps = max(0.05, 2.0 * float(m.group(1)) / 1.2)       # 2x margin over the typical estimate
    return dict(name=os.path.basename(os.path.abspath(layout_dir)), dies=dies, pads=rep["pads"],
                die_mm=max(w, h) / 1000, clock_mhz=round(1000.0 / rep.get("clock_ns", 40.0), 3),
                core_amps_per_die=amps, lanes=sum(1 for p in rep["pads"] if p[3].startswith("rx_d")))


def build(spec: dict, out: str, jar: str = None, passes: int = 60, timeout: int = 4 * 3600) -> dict:
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    name = spec.get("name", "hardwire").replace(" ", "_") + f"_{spec['dies']}die"
    rep = dict(spec={k: v for k, v in spec.items() if k != "pads"})
    t0 = time.time()
    if spec.get("big"):
        B = D.build_big(spec)
        B.name = name
        W, H = PCB.place_big(B)
        rep["package"] = B.spec["package"]
    else:
        B = D.build(spec)
        B.name = name
        W, H = PCB.place(B)
        rep["package"] = f"QFN-{B.spec['package_pins']}"
    rep["board_mm"] = [W, H]
    rep["layers"] = len(getattr(B, "stack", PCB.STACK4))
    rep["parts"] = len(B.parts)
    rep["nets"] = len(B.nets())
    if spec.get("big"):
        rep["links"] = PCB.link_route(B, {n: i + 1 for i, n in enumerate(B.nets())})
        _log(f"links: {rep['links']['straight']} straight, {rep['links']['turns']} round the row ends, "
             f"{len(rep['links']['skipped'])} left to the autorouter; lane skew within a hop "
             f"{rep['links']['skew_ps_straight']} ps straight, {rep['links']['skew_ps_turn']} ps round a turn")
    rep["fanout"] = PCB.fanout(B, {n: i + 1 for i, n in enumerate(B.nets())})
    _log(f"fanout: {rep['fanout']}")
    if spec.get("big"):
        from . import power as PWR
        nc = {n: i + 1 for i, n in enumerate(B.nets())}
        rep["power"] = PWR.power_islands(B, nc)
        amps = spec.get("chip_w", 10.0) / spec.get("core_v", 0.75)
        drops = []
        for k in range(spec["dies"]):
            drops.append(PWR.ir_drop(B, f"VCORE{k}", amps, copper_mm=getattr(B, "copper", {}).get("In4.Cu", 0.0175)))
        worst = max(drops, key=lambda d: d["drop_mv"])
        rep["power"].update(core_amps=round(amps, 1), worst_drop_mv=worst["drop_mv"],
                            worst_drop_pct=round(worst["drop_mv"] / 10 / spec.get("core_v", 0.75), 2),
                            worst_die=drops.index(worst), worst_detail=worst)
        _log(f"power: {rep['power']}")
    _log(f"design: {len(B.parts)} parts, {len(B.nets())} nets, {W:.0f} x {H:.0f} mm, dies in {rep['package']}")
    PCB.write_project(os.path.join(out, name + ".kicad_pro"), name)
    PCB.write_pcb(B, os.path.join(out, name + ".kicad_pcb"))
    SCH.write_sch(B, os.path.join(out, name + ".kicad_sch"), name)
    jar = jar or os.environ.get("FREEROUTING_JAR")
    if spec.get("big"):
        # one big board: the grid router (Freerouting does not scale to tens of thousands of vias)
        from . import gridroute
        _log("route: grid router ...")
        t1 = time.time()
        st = gridroute.route_board(B, {n: i + 1 for i, n in enumerate(B.nets())}, skip=getattr(B, "link_nets", []),
                                   log=_log)
        st["seconds"] = round(time.time() - t1)
        rep["route"] = st
        B.routes = B.grid_sexpr
        PCB.write_pcb(B, os.path.join(out, name + ".kicad_pcb"), B.routes, outer_gnd=True)
        _log(f"route: {st['routed']}/{st['nets']} nets, {st['segments']} segments, {st['vias']} vias, "
             f"{len(st['failed'])} failed {st['failed'][:8]} in {st['seconds']} s")
        if st["failed"] and jar:
            # the few nets the grid router could not finish (fine-pitch pins in a crowded corner):
            # Freerouting, with everything else on the board fixed in its way
            _log(f"route: Freerouting for {st['failed']} ...")
            B.pre_routes = B.grid_sexpr
            rest = route(out, name, B, jar, passes, timeout, fresh=False)
            st["freerouting"] = rest
    elif jar:
        _log("route: Freerouting ...")
        rep["route"] = route(out, name, B, jar, passes, timeout)
        _log(f"route: {rep['route']}")
    else:
        rep["route"] = "skipped (set FREEROUTING_JAR)"
    pcbf = os.path.join(out, name + ".kicad_pcb")
    rpt = os.path.join(out, name + "_drc.rpt")
    st = _pcbnew(f"PCB = {pcbf!r}\nRPT = {rpt!r}\n" + FILL_AND_CHECK, out)
    rep["board"] = json.loads(st.strip().splitlines()[-1])
    rep["drc"] = drc_summary(rpt)
    _log(f"drc: {rep['drc']}")
    rep["netlist_parity"] = netlist_parity(out, name, B)
    _log(f"schematic vs board: {rep['netlist_parity']['mismatches']} mismatches over {rep['netlist_parity']['pins_checked']} pins")
    rep["fab"] = fab(out, name, B)
    rep["firmware"] = firmware(out, B)
    rep["renders"] = render(out, name)
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(out, "board.json"), "w"), indent=1, default=str)
    _log(f"done in {rep['seconds']} s -> {out}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire board", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="a `hardwire layout` output folder, or a board spec .json; "
                                              "omitted: the default pad ring of chiptop")
    ap.add_argument("-o", "--out", default="board_out")
    ap.add_argument("--dies", type=int, default=1)
    ap.add_argument("--die-mm", type=float, default=2.0, help="die edge (without a layout folder)")
    ap.add_argument("--clock-mhz", type=float, default=25.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--passes", type=int, default=60, help="Freerouting passes")
    ap.add_argument("--plan", metavar="MODEL", help="one board for a whole multi-chip plan, e.g. kimi-k2")
    ap.add_argument("--node", default="n3")
    ap.add_argument("--wbits", type=int, default=2)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--lanes", type=int, default=64, help="link lanes per direction (fast link)")
    a = ap.parse_args(argv)
    if a.plan:
        spec = spec_from_plan(a.plan, a.node, a.wbits, a.context, a.lanes)
    elif a.source and os.path.isdir(a.source):
        spec = spec_from_layout(a.source, a.dies)
    elif a.source:
        spec = json.load(open(a.source))
        spec["dies"] = a.dies or spec.get("dies", 1)
    else:
        from ..llm.chiptop import pad_list
        spec = dict(name="hardwire", dies=a.dies, pads=pad_list(4), die_mm=a.die_mm, clock_mhz=a.clock_mhz,
                    core_amps_per_die=0.2, lanes=4)
    if a.name:
        spec["name"] = a.name
    rep = build(spec, a.out, passes=a.passes)
    print(json.dumps({k: rep[k] for k in ("board_mm", "parts", "route", "drc", "netlist_parity")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
