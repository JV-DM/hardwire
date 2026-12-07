"""Full-chip layout of one die on IHP SG13G2: from a compiled die folder to a GDSII a fab accepts.

    hardwire layout DIE_DIR -o OUT --platform ORFS/flow/platforms/ihp-sg13g2 [--clock-ns 40]

Steps (each one leaves its files in OUT, so a long run can be resumed with --from STEP):

  roms      every weight, classifier, requantization, SiLU and RoPE ROM as hard macros: array
            GDS, LEF, Liberty (typical and slow corner), LVS netlist, plus the wrapper RTL
  synth     Yosys: chip_top (engine, SPI port, link, pads) to SG13G2 standard cells; SRAM, ROM
            arrays and I/O cells stay as macros
  floorplan die size from the cell and macro area, I/O ring (IHP sg13g2_io cells, bond pads),
            macros packed on shelves with channels for their periphery logic, power grid
            (TopMetal ring tied to the supply pads, TopMetal stripes, Metal5 over the macros)
  place     global + detailed placement, electrical repair (slew, capacitance, fanout)
  cts       clock tree
  route     global and detailed routing (Metal2-Metal5), antenna repair, filler cells,
            metal fill; timing at the typical and slow corners
  gds       DEF + every cell's GDS (standard cells, I/O, bond pads, SRAMs, ROM arrays) merged
            into one GDSII, IHP seal ring around the die
  signoff   IHP KLayout DRC (main rule tables) on the whole chip; LVS of the whole chip
            against the netlist OpenROAD writes (write_cdl) when --lvs is given

Needs Yosys, OpenROAD and KLayout; IHP_PDK (for DRC/LVS and the seal ring) as for the ROM signoff.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
from typing import Dict, List, Tuple

from ..physical import DONT_USE, FILL, _tool

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
STEPS = ["roms", "synth", "floorplan", "place", "cts", "route", "gds", "signoff"]
IO_LEN, BOND, SEAL_OFF, RING_GAP = 180.0, 70.0, 70.0, 45.0
ROW_H, SITE_W = 3.78, 0.48
# foundry IP compared at its pins only (IHP verifies its SRAM macros): the macro and its leaf cells
LVS_BLACKBOX = ["RM_IHPSG13_*", "RSC_IHPSG13_*"]


def _log(msg):
    print(f"[hardwire layout] {msg}", flush=True)


def _run(cmd, cwd, logf, timeout):
    with open(logf, "w") as lg:
        r = subprocess.run(cmd, cwd=cwd, stdout=lg, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, open(logf).read()


# ------------------------------------------------------------------ step 1: ROM macros
def make_roms(die: str, im, out: str) -> Dict:
    from ..rom.emit import emit, emit_tables
    rd = os.path.join(out, "rom")
    e = emit(im, rd, gds=True)
    t = emit_tables(im, rd, gds=True)
    macros = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(rd, "*_seg*.lef")))
    return dict(synth_files=e["synth_files"] + t["synth_files"], macros=macros,
                macro_area_mm2=(e["macro_area_um2"] + t["macro_area_um2"]) / 1e6)


# ------------------------------------------------------------------ step 2: synthesis
def synthesize(die: str, out: str, P: Dict, rom: Dict, srams: List[str], clock_ns: float, timeout: int) -> Dict:
    yosys = _tool("yosys", "YOSYS")
    sd = os.path.join(out, "synth")
    os.makedirs(sd, exist_ok=True)
    libs = [P["lib"], f"{P['dir']}/lib/sg13g2_io_typ_1p2V_3p3V_25C.lib"]
    libs += [f"{P['dir']}/lib/{m}_typ_1p20V_25C.lib" for m in srams]
    libs += [os.path.join(out, "rom", m + ".lib") for m in rom["macros"]]
    du = " ".join(f"-dont_use {c}" for c in DONT_USE)
    srcs = [os.path.join(die, "llm_engine.v"), os.path.join(die, "chip_top.v")] + rom["synth_files"]
    ys = "\n".join(f"read_liberty -lib -ignore_miss_dir -setattr blackbox {l}" for l in libs) + f"""
{chr(10).join(f'read_verilog -sv -DSYNTHESIS -DSRAM_MACROS -DMASK_ROM -DMASK_ROM_TABLES {os.path.abspath(s)}' for s in srcs)}
hierarchy -check -top chip_top
synth -flatten -top chip_top -noabc
opt -purge
techmap -map {P['latch']}
dfflibmap -liberty {P['lib']} {du}
opt
abc -liberty {P['lib']} -D {int(clock_ns * 1000)} {du}
opt_clean -purge
hilomap -singleton -hicell sg13g2_tiehi L_HI -locell sg13g2_tielo L_LO
setundef -zero
splitnets
insbuf -buf sg13g2_buf_1 A X
opt_clean -purge
check
tee -o {sd}/synth_stat.txt stat -liberty {P['lib']}
write_verilog -noattr -noexpr -nohex -nodec {sd}/netlist.v
"""
    open(os.path.join(sd, "synth.ys"), "w").write(ys)
    rc, log = _run([yosys, "-q", "-l", os.path.join(sd, "yosys.log"), os.path.join(sd, "synth.ys")], die,
                   os.path.join(sd, "yosys.out"), timeout)
    if rc != 0:
        raise RuntimeError("Yosys failed:\n" + open(os.path.join(sd, "yosys.log")).read()[-3000:])
    st = open(os.path.join(sd, "synth_stat.txt")).read()
    m = re.search(r"Chip area for (?:top )?module '\\?chip_top':\s*([\d.]+)", st)
    cells = re.search(r"Number of cells:\s+(\d+)", st) or re.search(r"^\s*(\d+)\s+\S+\s+cells\s*$", st, re.M)
    return dict(netlist=os.path.join(sd, "netlist.v"), cell_area_um2=float(m.group(1)) if m else None,
                cells=int(cells.group(1)) if cells else None)


# ------------------------------------------------------------------ step 3: floorplan
def lef_size(path: str, name: str) -> Tuple[float, float]:
    t = open(path).read()
    m = re.search(r"MACRO\s+" + re.escape(name) + r"\b.*?SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", t, re.S)
    return float(m.group(1)), float(m.group(2))


def macro_instances(netlist: str, masters: Dict[str, Tuple[float, float]]) -> List[Tuple[str, str]]:
    out = []
    pat = re.compile(r"^\s*(\w+)\s+(\\\S+|\w+)\s*\(", re.M)
    for m in pat.finditer(open(netlist).read()):
        if m.group(1) in masters:
            out.append((m.group(2).lstrip("\\"), m.group(1)))
    return out


def pack(macros: List[Tuple[str, str]], sizes: Dict[str, Tuple[float, float]], core_w: float,
         chan_x: float = 30.0, chan_y: float = 24.0):
    """shelf packing, tallest first; every macro keeps a channel to its right (wordline drivers,
    decoders) and above (bitline samplers, column mux). Returns placements and the height used."""
    order = sorted(macros, key=lambda m: (-sizes[m[1]][1], m[1], m[0]))
    x = y = shelf_h = 0.0
    pl = []
    for inst, master in order:
        w, h = sizes[master]
        if x > 0 and x + w + chan_x > core_w:
            x, y, shelf_h = 0.0, y + shelf_h, 0.0
        pl.append((inst, master, x, y))
        x += w + chan_x
        shelf_h = max(shelf_h, h + chan_y)
    return pl, y + shelf_h


def plan_floor(cell_area: float, macros, sizes, util: float, pads_per_side: int):
    """core size (square-ish) holding the macros on shelves plus the logic at `util` density"""
    marea = sum(sizes[m][0] * sizes[m][1] for _, m in macros)
    side = math.sqrt(cell_area / util + marea * 1.6) + 20
    side = max(side, max((sizes[m][0] for _, m in macros), default=0) + 40)
    ring_min = pads_per_side * 80.0 + 2 * IO_LEN + 40 - 2 * (IO_LEN + RING_GAP)
    side = max(side, ring_min)
    for _ in range(200):
        pl, used = pack(macros, sizes, side - 20)
        free = side * (side - 20) - sum((sizes[m][0] + 30) * (sizes[m][1] + 24) for _, m in macros)
        if used <= side - 20 and free * util >= cell_area * 1.0:
            break
        side *= 1.04
    # snap to rows / sites
    cw = math.ceil(side / SITE_W) * SITE_W
    ch = math.ceil(side / ROW_H) * ROW_H
    return cw, ch, pl


def floorplan_tcl(P, out, netlist, srams, roms, clock_ns, die_w, die_h, core, placements, pads) -> str:
    sram_lef = " ".join(f"{P['dir']}/lef/{m}.lef" for m in srams)
    rom_lef = " ".join(os.path.join(out, "rom", m + ".lef") for m in roms)
    libs = [P["lib"], f"{P['dir']}/lib/sg13g2_io_typ_1p2V_3p3V_25C.lib"] + \
           [f"{P['dir']}/lib/{m}_typ_1p20V_25C.lib" for m in srams] + [os.path.join(out, "rom", m + ".lib") for m in roms]
    cx0, cy0, cx1, cy1 = core
    rows = {s: [i for side, i, c, n in pads if side == s] for s in ("west", "north", "east", "south")}
    lo = BOND + SEAL_OFF + IO_LEN
    pad_cmds = []
    for side, row in (("west", "IO_WEST"), ("north", "IO_NORTH"), ("east", "IO_EAST"), ("south", "IO_SOUTH")):
        span = (die_h if side in ("west", "east") else die_w) - 2 * lo
        insts = [(i, c, n) for sd, i, c, n in pads if sd == side]
        for k, (inst, cell, name) in enumerate(insts):
            pitch = span / len(insts)
            loc = lo + pitch * k + (pitch - 80.0) / 2          # lower / left edge of the 80 um cell
            # supply pads have no signal, synthesis drops them: created here from their master
            master = f"-master {cell} " if name in ("vdd", "vss", "iovdd", "iovss") else ""
            pad_cmds.append(f"place_pad {master}-row {row} -location {loc:.2f} {{{inst}}}")
    pad_cmds = "\n".join(pad_cmds)
    place = "\n".join(
        f'place_macro_at {{{inst}}} {cx0 + 10 + x:.2f} {cy0 + 10 + y:.2f}' for inst, m, x, y in placements)
    return f"""# generated by hardwire.llm.fullchip: floorplan, pad ring, macros, power grid
source {out}/flow/common.tcl
read_verilog {netlist}
link_design chip_top
source {out}/flow/constraints.sdc
source {out}/flow/gconnect.tcl
initialize_floorplan -site CoreSite -die_area {{0 0 {die_w:.2f} {die_h:.2f}}} -core_area {{{cx0:.2f} {cy0:.2f} {cx1:.2f} {cy1:.2f}}}
source {P['tracks']}

# ---- pad ring (IHP sg13g2_io): sites at bond pad + seal ring distance from the die edge
make_fake_io_site -name IOLibSite -width 1 -height {IO_LEN}
make_fake_io_site -name IOLibCSite -width {IO_LEN} -height {IO_LEN}
make_io_sites -horizontal_site IOLibSite -vertical_site IOLibSite -corner_site IOLibCSite -offset {BOND + SEAL_OFF}
{pad_cmds}
place_corners sg13g2_Corner
foreach row {{IO_NORTH IO_EAST IO_SOUTH IO_WEST}} {{
  place_io_fill -row $row sg13g2_Filler10000 sg13g2_Filler4000 sg13g2_Filler2000 sg13g2_Filler1000 sg13g2_Filler400 sg13g2_Filler200
}}
connect_by_abutment
place_bondpad -bond bondpad_70x70 pad_* -offset "5.0 -{BOND}"
remove_io_rows

# ---- macros: shelves with channels for their periphery
proc place_macro_at {{name x y}} {{
  set inst [[ord::get_db_block] findInst $name]
  if {{$inst == "NULL"}} {{
    # names from Verilog escaped identifiers keep their brackets escaped in the database
    set inst [[ord::get_db_block] findInst [string map {{[ \\\\[ ] \\\\]}} $name]]
  }}
  if {{$inst == "NULL"}} {{ error "macro instance $name not found" }}
  $inst setOrient R0
  # ROM pins sit on the 0.42 um Metal3 track grid when the macro does; x on the 0.48 um grid
  set x [expr {{round($x / 0.48) * 0.48}}]
  set y [expr {{round($y / 0.42) * 0.42}}]
  $inst setLocation [ord::microns_to_dbu $x] [ord::microns_to_dbu $y]
  $inst setPlacementStatus FIRM
}}
{place}
cut_rows -halo_width_x 2 -halo_width_y 2

# ---- power: supply pads -> TopMetal ring -> TopMetal stripes -> Metal1 rails; Metal5 over macros
source {out}/flow/pdn.tcl
pdngen
write_db {out}/flow/1_floorplan.odb
"""


def common_tcl(P, out, srams, roms, clock_ns) -> str:
    sram_lef = [f"{P['dir']}/lef/{m}.lef" for m in srams]
    rom_lef = [os.path.join(out, "rom", m + ".lef") for m in roms]
    libs = [P["lib"], f"{P['dir']}/lib/sg13g2_io_typ_1p2V_3p3V_25C.lib"] + \
           [f"{P['dir']}/lib/{m}_typ_1p20V_25C.lib" for m in srams] + [os.path.join(out, "rom", m + ".lib") for m in roms]
    lefs = [P["tech_lef"], P["sc_lef"], f"{P['dir']}/lef/sg13g2_io.lef", f"{P['dir']}/lef/bondpad_70x70.lef"] + sram_lef + rom_lef
    return "\n".join(f"read_lef {l}" for l in lefs) + "\n" + "\n".join(f"read_liberty {l}" for l in libs) + "\n"


def constraints(clock_ns: float) -> str:
    return f"""create_clock -name clk -period {clock_ns} [get_ports clk]
set_clock_uncertainty -setup 0.5 [get_clocks clk]
set_clock_uncertainty -hold 0.05 [get_clocks clk]
# host port and link inputs pass through synchronizers in the core clock domain
set_input_delay [expr {clock_ns} * 0.2] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {clock_ns} * 0.2] -clock clk [all_outputs]
set_false_path -from [get_ports {{sck cs_n mosi rx_strobe rx_valid rx_d*}}]
set_load 5.0 [all_outputs]
"""


def pdn_tcl() -> str:
    return """set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
define_pdn_grid -name {grid} -voltage_domains {CORE} -pins {TopMetal1 TopMetal2}
add_pdn_ring -grid {grid} -layers {TopMetal1 TopMetal2} -widths {8.0} -spacings {3.0} -core_offsets {6.0} -connect_to_pads
add_pdn_stripe -grid {grid} -layer {Metal1} -width {0.44} -pitch {7.56} -offset {0} -followpins -extend_to_core_ring
add_pdn_stripe -grid {grid} -layer {TopMetal1} -width {2.2} -pitch {50.4} -offset {13.6} -extend_to_core_ring
add_pdn_stripe -grid {grid} -layer {TopMetal2} -width {2.2} -pitch {50.4} -offset {13.6} -extend_to_core_ring
add_pdn_connect -grid {grid} -layers {Metal1 TopMetal1}
add_pdn_connect -grid {grid} -layers {TopMetal1 TopMetal2}
# macros (SRAM and ROM arrays have their supplies on Metal4): Metal5 straps up to TopMetal1
define_pdn_grid -macro -default -name {macro} -voltage_domains {CORE} -halo {1.0 1.0} -starts_with POWER -grid_over_boundary
add_pdn_stripe -grid {macro} -layer {Metal5} -width {1.8} -pitch {12.0} -offset {3.0}
add_pdn_connect -grid {macro} -layers {Metal4 Metal5}
add_pdn_connect -grid {macro} -layers {Metal5 TopMetal1}
"""


def gconnect_tcl() -> str:
    return """add_global_connection -net {VDD} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -pin_pattern {^VDD!$} -power
add_global_connection -net {VDD} -pin_pattern {^VDDARRAY!$} -power
add_global_connection -net {VDD} -pin_pattern {^vdd$} -power
add_global_connection -net {VSS} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -pin_pattern {^VSS!$} -ground
add_global_connection -net {VSS} -pin_pattern {^vss$} -ground
add_global_connection -net {IOVDD} -pin_pattern {^iovdd$} -power
add_global_connection -net {IOVSS} -pin_pattern {^iovss$} -ground
global_connect
"""


def stage_tcl(P, out, stage: str, clock_ns: float, threads: int, cdl_masters=(), density=0.62) -> str:
    head = f"source {out}/flow/common.tcl\n"
    if stage == "place":
        return head + f"""read_db {out}/flow/1_floorplan.odb
source {out}/flow/constraints.sdc
source {P['setrc']}
set_dont_use {{{' '.join(DONT_USE)}}}
global_placement -density {density:.3f} -pad_left 1 -pad_right 1 -skip_io
estimate_parasitics -placement
repair_design -max_wire_length 800
repair_tie_fanout -separation 2 sg13g2_tiehi/L_HI
repair_tie_fanout -separation 2 sg13g2_tielo/L_LO
detailed_placement -max_displacement {{2000 400}}
check_placement
write_db {out}/flow/2_place.odb
"""
    if stage == "cts":
        return head + f"""read_db {out}/flow/2_place.odb
source {out}/flow/constraints.sdc
source {P['setrc']}
set_dont_use {{{' '.join(DONT_USE)}}}
clock_tree_synthesis -root_buf sg13g2_buf_16 -buf_list {{sg13g2_buf_4 sg13g2_buf_8}} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_clock_nets
if {{[catch {{repair_timing -hold -hold_margin 0.05}} err]}} {{ puts "repair_timing: $err" }}
detailed_placement -max_displacement {{2000 400}}
check_placement
write_db {out}/flow/3_cts.odb
"""
    if stage == "route":
        return head + f"""read_db {out}/flow/3_cts.odb
source {out}/flow/constraints.sdc
source {P['setrc']}
set_propagated_clock [all_clocks]
set_thread_count {threads}
set_routing_layers -signal Metal2-Metal5 -clock Metal2-Metal5
set_global_routing_layer_adjustment Metal2-Metal5 0.10
global_route -congestion_iterations 60 -allow_congestion -guide_file {out}/flow/route.guide
repair_antennas -iterations 3
detailed_placement -max_displacement {{2000 400}}
check_placement
global_route -congestion_iterations 60 -allow_congestion -guide_file {out}/flow/route.guide
write_db {out}/flow/4_groute.odb
write_guides {out}/flow/route.guide
"""
    if stage == "droute":
        # a fresh process: the global router's memory is gone before the detailed router starts
        return head + f"""read_db {out}/flow/4_groute.odb
read_guides {out}/flow/route.guide
source {out}/flow/constraints.sdc
source {P['setrc']}
set_propagated_clock [all_clocks]
set_thread_count {threads}
detailed_route -output_drc {out}/reports/route_drc.rpt -bottom_routing_layer Metal2 -top_routing_layer Metal5 -droute_end_iter 40 -verbose 1
check_antennas -report_file {out}/reports/antenna.rpt
filler_placement {{{' '.join(FILL)}}}
global_connect
density_fill -rules {P['dir']}/fill.json
write_db {out}/flow/5_route.odb
estimate_parasitics -placement
puts "METRIC_BEGIN"
report_design_area
report_worst_slack -max
report_worst_slack -min
report_tns
puts "METRIC_END"
report_checks -path_delay max -format full_clock_expanded > {out}/reports/timing_typ_max.rpt
report_checks -path_delay min > {out}/reports/timing_typ_min.rpt
report_power > {out}/reports/power_typ.rpt
write_def {out}/final/chip_top.def
write_verilog {out}/final/chip_top.v
write_verilog -include_pwr_gnd {out}/final/chip_top_pg.v
"""
    if stage == "cdl":
        return head + f"""read_db {out}/flow/5_route.odb
global_connect
write_cdl -include_fillers -masters {{{' '.join(cdl_masters)}}} {out}/final/chip_top.cdl
"""
    raise ValueError(stage)


def run_openroad(out, stage, tcl, timeout):
    f = os.path.join(out, "flow", f"{stage}.tcl")
    open(f, "w").write(tcl)
    rc, log = _run([_tool("openroad", "OPENROAD"), "-no_init", "-exit", f], out,
                   os.path.join(out, "logs", f"{stage}.log"), timeout)
    bad = [l for l in log.splitlines() if l.startswith("[ERROR")]
    if rc != 0 or bad:
        raise RuntimeError(f"OpenROAD {stage} failed (logs/{stage}.log):\n" + "\n".join(bad[-20:] or log.splitlines()[-30:]))
    return log


def cdl_masters(P, out, srams, roms, for_write=False):
    """subcircuit files for OpenROAD's write_cdl (for_write: SRAM pins spelled A_DIN[3] like the
    LEF, so write_cdl can order the instance's nets) or for LVS (IHP's A_DIN<3>, like the GDS labels)"""
    d = P["dir"]
    # bond pads are metal only: an empty subcircuit, so the netlist names their pin
    extra = os.path.join(out, "flow", "bondpad.cdl")
    open(extra, "w").write(".SUBCKT bondpad_70x70 pad\n.ENDS\n")
    sram = []
    for m in srams:
        f = f"{d}/cdl/{m}.cdl"
        if for_write:
            g = os.path.join(out, "flow", m + "_lefnames.cdl")
            open(g, "w").write(re.sub(r"<(\d+)>", r"[\1]", open(f).read()))
            f = g
        sram.append(f)
    return ([f"{d}/cdl/sg13g2_stdcell.cdl", f"{d}/cdl/sg13g2_io.cdl", extra] + sram
            + [os.path.join(out, "rom", m + ".cir") for m in roms])


def lvs(gds, out, timeout, masters=()):
    """LVS of everything inside the I/O ring: standard cells, ROM arrays (transistor level), SRAM
    macros (at their pins), every wire, against the netlist OpenROAD wrote. The I/O ring (pad
    cells, bond pads, corner and filler cells) and the seal ring are IHP's verified library and
    are left out on both sides; their connections to the core are checked by the router's
    connectivity and by DRC."""
    import klayout.db as db
    ring = re.compile(r"^(sg13g2_[A-Z].*|bondpad_70x70|sealring)$")
    ly = db.Layout()
    ly.read(gds)
    top = ly.cell("chip_top")
    for inst in list(top.each_inst()):
        if ring.match(inst.cell.name):
            inst.delete()
    ly.cleanup()
    core_gds = os.path.join(out, "final", "chip_top_core.gds")
    ly.write(core_gds)
    cdl = os.path.join(out, "final", "chip_top_lvs.cdl")
    with open(cdl, "w") as f:
        for m in masters:
            f.write(f"* ---- {os.path.basename(m)}\n" + open(m).read() + "\n")
        top_net = open(os.path.join(out, "final", "chip_top.cdl")).read()
        keep = []
        for line in re.sub(r"\n\+", " ", top_net).splitlines():
            parts = line.split()
            if parts and parts[0].upper().startswith("X") and ring.match(parts[-1]):
                continue
            keep.append(line)
        f.write("\n".join(keep) + "\n")
    rep = os.path.join(out, "reports", "lvs_chip.lvsdb")
    pats = ", ".join(f"'{p}'" for p in LVS_BLACKBOX)
    os.environ["LVS_PRE_COMPARE"] = "\n".join([
        f"bb_patterns = [{pats}]",
        "[netlist, schematic].each do |nl|",
        "  names = nl.each_circuit.collect { |c| c.name }",
        "  names.each do |n|",
        "    c = nl.circuit_by_name(n)",
        "    c.blank if c && bb_patterns.any? { |p| File.fnmatch(p, n, File::FNM_CASEFOLD) }",
        "  end",
        # sub-circuits only used inside the black boxes (and the left-out ring) have no users left
        "  loop do",
        "    gone = nl.each_circuit.collect { |c| c.name }.select { |n| n.upcase != 'CHIP_TOP' && nl.circuit_by_name(n).each_ref.to_a.empty? }",
        "    break if gone.empty?",
        "    gone.each { |n| c = nl.circuit_by_name(n)",
        "      nl.remove(c) if c }",
        "  end",
        "end"])
    try:
        rc, log = _run([os.path.join(ROOT, "tools", "rom_signoff.sh"), "lvs", core_gds, "chip_top", cdl, rep], out,
                       os.path.join(out, "logs", "lvs.log"), timeout)
    finally:
        os.environ.pop("LVS_PRE_COMPARE", None)
    return dict(match="Netlists match" in log, scope="inside the I/O ring", log="logs/lvs.log",
                black_boxes=["RM_IHPSG13_* (IHP SRAM)"])


# ------------------------------------------------------------------ step 7: GDS
def write_chip_gds(out, P, srams, roms, die_w, die_h, seal=True, clean=True, path=None) -> str:
    import klayout.db as db
    tech = db.Technology()
    tech.load(P["lyt"])
    opt = tech.load_layout_options
    cfg = opt.lefdef_config
    cfg.map_file = P["map"]
    cfg.lef_files = [P["tech_lef"], P["sc_lef"], f"{P['dir']}/lef/sg13g2_io.lef", f"{P['dir']}/lef/bondpad_70x70.lef"] + \
        [f"{P['dir']}/lef/{m}.lef" for m in srams] + [os.path.join(out, "rom", m + ".lef") for m in roms]
    cfg.read_lef_with_def = False
    cfg.macro_resolution_mode = 1
    ly = db.Layout()
    ly.read(os.path.join(out, "final", "chip_top.def"), opt)
    top = ly.cell("chip_top")
    srcs = [P["gds"], f"{P['dir']}/gds/sg13g2_io.gds", f"{P['dir']}/gds/bondpad_70x70.gds"] + \
           [f"{P['dir']}/gds/{m}.gds" for m in srams] + [os.path.join(out, "rom", m + ".gds") for m in roms]
    have = {}
    for s in srcs:
        src = db.Layout()
        src.read(s)
        for c in src.each_cell():
            have.setdefault(c.name, (s, src))
    missing = []
    loaded = {}
    for ci in list(top.each_child_cell()):
        c = ly.cell(ci)
        name = c.name
        if name not in have:
            if not name.upper().startswith("VIA") and "FILL" not in name.upper():
                missing.append(name)
            continue
        src = have[name][1]
        c.clear()
        c.copy_tree(src.cell(name))
    for c in [ly.cell(i) for i in range(ly.cells())]:
        if c is not None and c.cell_index() != top.cell_index() and c.parent_cells() == 0:
            c.delete()
    # the detailed router occasionally leaves a corner notch narrower than the KLayout deck allows
    # where two of its own wires meet: close notches below 0.16 um in the top cell's routing (shapes
    # of different nets are >= 0.21 um apart, so they are never merged)
    for gl in ((10, 30, 50, 67) if clean else ()):
        li = ly.find_layer(gl, 0)
        if li is None:
            continue
        reg = db.Region(top.shapes(li))
        reg.merged_semantics = True
        closed = reg.sized(80).sized(-80)
        # where two wires only meet diagonally (a neck thinner than the 0.2 um minimum width), widen
        # the joint, provided the added metal keeps 0.21 um to every other shape
        for ep in closed.width_check(200).each():
            b = ep.bbox().enlarged(100, 100)
            patch = db.Region(b) - closed
            local = closed.interacting(db.Region(b))
            others = closed - local
            if (patch.sized(210) & others).is_empty():
                # the patched net alone is closed again, so the patch leaves no notch of its own
                fixed = (local + patch).merged().sized(110).sized(-110)
                if (fixed.sized(210) & others).is_empty():
                    closed = (others + fixed).merged()
        top.shapes(li).clear()
        top.shapes(li).insert(closed)
    if seal:
        add_sealring(ly, top, die_w, die_h)
    path = path or os.path.join(out, "final", "chip_top.gds")
    ly.write(path)
    return path, sorted(set(missing))


def add_sealring(ly, top, die_w, die_h):
    """IHP's own seal ring PCell (needs IHP_PDK and the pycell4klayout-api shim on PYTHONPATH)"""
    import sys
    import types
    import klayout.db as db
    pdk = os.environ.get("IHP_PDK", "")
    sys.modules.setdefault("imp", types.ModuleType("imp"))     # pypreprocessor still imports it
    for p in (os.path.join(pdk, "libs.tech", "klayout", "python"), os.environ.get("IHP_PYCELL_API", "")):
        if p and p not in sys.path:
            sys.path.append(p)
    import sg13g2_pycell_lib  # noqa: F401  (registers the SG13_dev library)
    lib = next(db.Library.library_by_id(i) for i in db.Library.library_ids()
               if db.Library.library_by_id(i).name() == "SG13_dev")
    pid = lib.layout().pcell_id("sealring")
    edge = 25.0                                    # the PCell's default edge box
    ci = ly.add_pcell_variant(lib, pid, {"l": f"{die_w - 2 * edge:.3f}u", "w": f"{die_h - 2 * edge:.3f}u"})
    ly.cell(ci).flatten(True)
    top.insert(db.DCellInstArray(ci, db.DTrans(0, 0)))


# ------------------------------------------------------------------ step 8: signoff
def drc(gds, out, timeout):
    rep = os.path.join(out, "reports", "drc_chip.lyrdb")
    rc, log = _run([os.path.join(ROOT, "tools", "rom_signoff.sh"), "drc", gds, "chip_top", rep], out,
                   os.path.join(out, "logs", "drc.log"), timeout)
    import klayout.rdb as rdb
    d = rdb.ReportDatabase("")
    d.load(rep)
    found = {c.name(): c.num_items() for c in d.each_category() if c.num_items() > 0}
    # IHP marks recommendations with an R after the rule letter (Pad.fR, ...): reported, not errors
    rec = {k: v for k, v in found.items() if re.match(r"^[^.]+\.[a-z]+R(_|$)", k)}
    return dict(errors={k: v for k, v in found.items() if k not in rec}, recommended=rec)


def render(gds, png, P, width=1600):
    try:
        import klayout.lay as lay
    except Exception:
        return None
    lv = lay.LayoutView()
    lv.load_layout(gds, True)
    lyp = os.path.join(P["dir"], "sg13g2.lyp")
    if os.path.exists(lyp):
        lv.load_layer_props(lyp)
    lv.max_hier()
    lv.zoom_fit()
    lv.save_image(png, width, width)
    return png


def platform(pdir: str) -> Dict:
    pdir = os.path.abspath(pdir)
    return dict(dir=pdir, tech_lef=f"{pdir}/lef/sg13g2_tech.lef", sc_lef=f"{pdir}/lef/sg13g2_stdcell.lef",
                lib=f"{pdir}/lib/sg13g2_stdcell_typ_1p20V_25C.lib", gds=f"{pdir}/gds/sg13g2_stdcell.gds",
                lyt=f"{pdir}/sg13g2.lyt", map=f"{pdir}/sg13g2.map", setrc=f"{pdir}/setRC.tcl",
                tracks=f"{pdir}/make_tracks.tcl", latch=f"{pdir}/cells_latch.v")


# ------------------------------------------------------------------ driver
def build(die: str, out: str, pdir: str, im=None, clock_ns: float = 40.0, util: float = 0.55, lanes: int = 4,
          start: str = "roms", stop: str = "signoff", lvs_on: bool = False, threads: int = None, timeout: int = 48 * 3600):
    P = platform(pdir)
    out = os.path.abspath(out)
    die = os.path.abspath(die)
    for sub in ("flow", "logs", "reports", "final", "rom"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    stf = os.path.join(out, "reports", "layout.json")
    rep = json.load(open(stf)) if os.path.exists(stf) and start != "roms" else {}
    todo = STEPS[STEPS.index(start):STEPS.index(stop) + 1]
    threads = threads or os.cpu_count() or 1
    save = lambda: json.dump(rep, open(stf, "w"), indent=1, default=str)

    def timed(name, f, key=None):
        t0 = time.time()
        _log(f"{name} ...")
        r = f()
        rep.setdefault("seconds", {})[name] = round(time.time() - t0)
        if key:
            rep[key] = r
        save()
        return r

    if "roms" in todo:
        if im is None:
            raise ValueError("the ROM step needs the compiled images (im)")
        from .chiptop import prepare_die
        info = prepare_die(die, im, lanes, pdir, mask_rom=False)
        rep["sram_macros"] = info["sram_macros"]
        rep["pads"] = info["pads"]
        rep["frame_bits"] = info["frame_bits"]
        timed("roms", lambda: make_roms(die, im, out), "roms")
        _log(f"roms: {len(rep['roms']['macros'])} array macros, {rep['roms']['macro_area_mm2']:.3f} mm2")
    srams = sorted(rep["sram_macros"])
    roms = rep["roms"]["macros"]
    if "synth" in todo:
        timed("synth", lambda: synthesize(die, out, P, rep["roms"], srams, clock_ns, timeout), "synth")
        _log(f"synth: {rep['synth']['cells']:,} cells, {rep['synth']['cell_area_um2'] / 1e6:.3f} mm2 of standard cells")
    if "floorplan" in todo:
        sizes = {m: lef_size(f"{P['dir']}/lef/{m}.lef", m) for m in srams}
        sizes.update({m: lef_size(os.path.join(out, "rom", m + ".lef"), m) for m in roms})
        macros = macro_instances(rep["synth"]["netlist"], sizes)
        per_side = max(sum(1 for p in rep["pads"] if p[0] == s) for s in ("west", "north", "east", "south"))
        cw, ch, pl = plan_floor(rep["synth"]["cell_area_um2"], macros, sizes, util, per_side)
        m = BOND + SEAL_OFF + IO_LEN + RING_GAP
        # whole microns: the seal ring PCell stays on its grid
        die_w, die_h = float(math.ceil(cw + 2 * m)), float(math.ceil(ch + 2 * m))
        core = (m, m, m + cw, m + ch)
        rep["floorplan"] = dict(die_um=[die_w, die_h], core_um=list(core), die_mm2=die_w * die_h / 1e6,
                                macros=len(macros), placements=pl)
        rep["clock_ns"] = clock_ns
        open(os.path.join(out, "flow", "common.tcl"), "w").write(common_tcl(P, out, srams, roms, clock_ns))
        open(os.path.join(out, "flow", "gconnect.tcl"), "w").write(gconnect_tcl())
        open(os.path.join(out, "flow", "constraints.sdc"), "w").write(constraints(clock_ns))
        open(os.path.join(out, "flow", "pdn.tcl"), "w").write(pdn_tcl())
        timed("floorplan", lambda: run_openroad(out, "floorplan", floorplan_tcl(
            P, out, rep["synth"]["netlist"], srams, roms, clock_ns, die_w, die_h, core, pl, rep["pads"]), timeout))
        _log(f"floorplan: die {die_w / 1000:.2f} x {die_h / 1000:.2f} mm, {len(macros)} macros")
    fp = rep.get("floorplan", {})
    if fp:
        cx0, cy0, cx1, cy1 = fp["core_um"]
        free = (cx1 - cx0) * (cy1 - cy0) - sum(
            (lef_size(f"{P['dir']}/lef/{m}.lef", m) if m in srams else lef_size(os.path.join(out, "rom", m + ".lef"), m))[0]
            * (lef_size(f"{P['dir']}/lef/{m}.lef", m) if m in srams else lef_size(os.path.join(out, "rom", m + ".lef"), m))[1]
            for _, m, _, _ in fp["placements"])
        # cell padding (one site each side) needs ~25% above the raw fill
        density = min(0.95, max(0.62, rep["synth"]["cell_area_um2"] / free * 1.3 + 0.08))
    else:
        density = 0.62
    for st in ("place", "cts", "route", "droute"):
        if (st if st != "droute" else "route") in todo:
            log = timed(st, lambda: run_openroad(out, st, stage_tcl(P, out, st, clock_ns, threads, density=density), timeout))
            if st == "droute":
                rep["route"] = route_metrics(out, log)
                _log(f"route: {rep['route']}")
    if "gds" in todo:
        dw, dh = rep["floorplan"]["die_um"]
        gds, missing = timed("gds", lambda: write_chip_gds(out, P, srams, roms, dw, dh,
                                                           seal=bool(os.environ.get("IHP_PDK"))))
        rep["gds"] = dict(path=gds, bytes=os.path.getsize(gds), cells_without_gds=missing)
        png = render(gds, os.path.join(out, "final", "chip_top.png"), P)
        rep["gds"]["png"] = png
        save()
        _log(f"gds: {gds} ({os.path.getsize(gds) / 1e6:.1f} MB)")
    if "signoff" in todo:
        if lvs_on:
            timed("cdl", lambda: run_openroad(out, "cdl", stage_tcl(P, out, "cdl", clock_ns, threads,
                                                                    cdl_masters(P, out, srams, roms, True)), timeout))
            rep["lvs"] = timed("lvs", lambda: lvs(rep["gds"]["path"], out, timeout, cdl_masters(P, out, srams, roms)))
            _log(f"lvs: {'netlists match' if rep['lvs']['match'] else 'MISMATCH (see ' + rep['lvs']['log'] + ')'}")
        rep["drc"] = timed("drc", lambda: drc(rep["gds"]["path"], out, timeout))
        _log(f"drc: {sum(rep['drc']['errors'].values())} rule violations {rep['drc']['errors']}; "
             f"recommendations not met: {rep['drc']['recommended']}")
    save()
    return rep


def route_metrics(out, log):
    res = {}
    met = log[log.index("METRIC_BEGIN"):log.index("METRIC_END")] if "METRIC_END" in log else ""
    m = re.search(r"Design area ([\d.]+) u\^2 (\d+)% utilization", met)
    if m:
        res["cell_area_um2"], res["utilization_pct"] = float(m.group(1)), int(m.group(2))
    sl = re.findall(r"worst slack (?:max |min )?(-?[\d.]+)", met)
    if len(sl) >= 2:
        res["setup_slack_ns"], res["hold_slack_ns"] = float(sl[0]), float(sl[1])
    m = re.search(r"tns (?:max )?(-?[\d.]+)", met)
    if m:
        res["tns_ns"] = float(m.group(1))
    f = os.path.join(out, "reports", "route_drc.rpt")
    res["route_drc"] = open(f).read().count("violation type") if os.path.exists(f) else 0
    f = os.path.join(out, "reports", "antenna.rpt")
    if os.path.exists(f):
        m = re.search(r"Net violations?:\s*(\d+)", open(f).read())
        res["antenna_nets"] = int(m.group(1)) if m else None
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire layout", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="llama2.c model .bin or hardwire .npz")
    ap.add_argument("tokenizer")
    ap.add_argument("-o", "--out", default="layout_out")
    ap.add_argument("--platform", default=os.environ.get("HARDWIRE_ORFS_PLATFORM"),
                    help="OpenROAD-flow-scripts flow/platforms/ihp-sg13g2 (I/O cells, SRAM macros)")
    ap.add_argument("--wbits", type=int, default=8)
    ap.add_argument("--context", type=int)
    ap.add_argument("--banks", type=int, default=1)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--clock-ns", type=float, default=40.0)
    ap.add_argument("--util", type=float, default=0.55, help="standard-cell density in the free core area")
    ap.add_argument("--from", dest="start", default="roms", choices=STEPS)
    ap.add_argument("--to", dest="stop", default="signoff", choices=STEPS)
    ap.add_argument("--lvs", action="store_true", help="also LVS the whole chip (slow for big dies)")
    a = ap.parse_args(argv)
    if not a.platform:
        raise SystemExit("--platform (or HARDWIRE_ORFS_PLATFORM) is required: the I/O and SRAM views come from ORFS")
    from .run_chip import build as compile_die
    from .intmodel import Params
    die = os.path.join(os.path.abspath(a.out), "die")
    im = None
    if a.start == "roms":
        _, _, _, im = compile_die(a.model, a.tokenizer, die, Params(WB=a.wbits), nb=a.banks, ap=a.heads,
                                  context=a.context)
    rep = build(die, a.out, a.platform, im, a.clock_ns, a.util, start=a.start, stop=a.stop, lvs_on=a.lvs)
    print(json.dumps({k: rep[k] for k in ("floorplan", "route", "drc") if k in rep}, indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
