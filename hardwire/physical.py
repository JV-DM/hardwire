"""Physical implementation on the open IHP SG13G2 130 nm process.

  Yosys     : RTL -> gate-level netlist with SG13G2 standard cells
  OpenROAD  : floorplan, power grid, placement, clock tree, timing repair,
              global + detailed routing, fill, timing/power/area reports
  KLayout   : DEF + cell GDS -> final GDSII (the file a fab manufactures from)

Tool locations are taken from the environment (YOSYS, OPENROAD) or PATH.
PDK files come from an OpenROAD-flow-scripts checkout (HARDWIRE_PLATFORM_DIR
pointing at flow/platforms/ihp-sg13g2).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional

DEFAULT_PLATFORM = os.environ.get(
    "HARDWIRE_PLATFORM_DIR",
    os.path.join(os.path.dirname(__file__), "..", "pdk", "ihp-sg13g2"))

DONT_USE = ["sg13g2_lgcp_1", "sg13g2_sighold", "sg13g2_slgcp_1", "sg13g2_dfrbp_2"]
FILL = ["sg13g2_decap_8", "sg13g2_decap_4", "sg13g2_fill_2", "sg13g2_fill_1"]


def _tool(name, env):
    p = os.environ.get(env) or shutil.which(name)
    if not p:
        raise FileNotFoundError(f"{name} not found (set ${env} or add it to PATH)")
    return p


def platform_files(pdir: str) -> Dict[str, str]:
    pdir = os.path.abspath(pdir)
    f = dict(dir=pdir, tech_lef=f"{pdir}/lef/sg13g2_tech.lef", sc_lef=f"{pdir}/lef/sg13g2_stdcell.lef",
             lib=f"{pdir}/lib/sg13g2_stdcell_typ_1p20V_25C.lib",
             lib_slow=f"{pdir}/lib/sg13g2_stdcell_slow_1p08V_125C.lib",
             gds=f"{pdir}/gds/sg13g2_stdcell.gds", lyt=f"{pdir}/sg13g2.lyt", map=f"{pdir}/sg13g2.map",
             rcx=f"{pdir}/IHP_rcx_patterns.rules", setrc=f"{pdir}/setRC.tcl",
             tracks=f"{pdir}/make_tracks.tcl", gconn=f"{pdir}/global_connect.tcl",
             latch=f"{pdir}/cells_latch.v")
    missing = [k for k, v in f.items() if k != "dir" and not os.path.exists(v)]
    if missing:
        raise FileNotFoundError(f"IHP SG13G2 platform files missing in {pdir}: {missing}")
    return f


def synthesize(rtl: List[str], top: str, outdir: str, clock_ns: float, pdir: str = DEFAULT_PLATFORM,
               timeout: int = 7200, area_only: bool = False) -> Dict:
    """area_only=True maps for minimum area (no delay target): faster, used for area studies."""
    P = platform_files(pdir)
    yosys = _tool("yosys", "YOSYS")
    os.makedirs(outdir, exist_ok=True)
    du = " ".join(f"-dont_use {c}" for c in DONT_USE)
    ys = f"""
read_liberty -lib -ignore_miss_dir -setattr blackbox {P['lib']}
{chr(10).join(f'read_verilog -sv {os.path.abspath(r)}' for r in rtl)}
hierarchy -check -top {top}
{f'''synth -flatten -top {top} -noabc -run :fine
memory_map
opt -full
techmap -map +/techmap.v -map {os.path.join(os.path.dirname(__file__), "..", "pdk", "ripple_lcu.v")}
opt -fast -full
clean''' if area_only else f'synth -flatten -top {top}'}
opt -purge
techmap -map {P['latch']}
dfflibmap -liberty {P['lib']} {du}
opt
abc -liberty {P['lib']} {'-script +strash;map,-a;topo' if area_only else f'-D {int(clock_ns * 1000)}'} {du}
opt_clean -purge
hilomap -singleton -hicell sg13g2_tiehi L_HI -locell sg13g2_tielo L_LO
setundef -zero
splitnets
insbuf -buf sg13g2_buf_1 A X
opt_clean -purge
check -assert
tee -o {outdir}/synth_stat.txt stat -liberty {P['lib']}
write_verilog -noattr -noexpr -nohex -nodec {outdir}/netlist.v
"""
    open(f"{outdir}/synth.ys", "w").write(ys)
    r = subprocess.run([yosys, "-q", "-l", f"{outdir}/synth.log", "-s", f"{outdir}/synth.ys"],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("yosys failed:\n" + (r.stderr or open(f"{outdir}/synth.log").read())[-3000:])
    # older OpenSTA parsers reject `signed` on gate-level port declarations
    nl = open(f"{outdir}/netlist.v").read()
    open(f"{outdir}/netlist.v", "w").write(re.sub(r"\b(input|output|wire|inout) signed ", r"\1 ", nl))
    stat = open(f"{outdir}/synth_stat.txt").read()
    m = re.search(r"Chip area for (?:top )?module '\\?\S+':\s+([\d.]+)", stat) or \
        re.search(r"Chip area[^:]*:\s+([\d.]+)", stat)
    cells = re.search(r"Number of cells:\s+(\d+)", stat) or re.search(r"^\s+(\d+)\s+[\d.]+\s+cells$", stat, re.M)
    flops = sum(int(n) for n, c in re.findall(r"(\d+)(?:\s+[\d.E+-]+)?\s+sg13g2_(dfr|dll|sdf)\w*", stat)) \
        if stat else 0
    return dict(netlist=f"{outdir}/netlist.v", area_um2=float(m.group(1)) if m else None,
                cells=int(cells.group(1)) if cells else None, flops=flops, stat=stat)


def place_and_route(netlist: str, top: str, outdir: str, clock_ns: float, pdir: str = DEFAULT_PLATFORM,
                    utilization: float = 45.0, die_um: Optional[tuple] = None,
                    activity: float = 0.1, timeout: int = 4 * 3600) -> Dict:
    P = platform_files(pdir)
    openroad = _tool("openroad", "OPENROAD")
    os.makedirs(outdir, exist_ok=True)
    if die_um:
        fp = f"initialize_floorplan -site CoreSite -die_area {{0 0 {die_um[0]} {die_um[1]}}} " \
             f"-core_area {{5.76 7.56 {die_um[0] - 5.76} {die_um[1] - 7.56}}}"
    else:
        fp = f"initialize_floorplan -site CoreSite -utilization {utilization} -aspect_ratio 1 -core_space 15.12"
    tcl = f"""
read_lef {P['tech_lef']}
read_lef {P['sc_lef']}
read_liberty {P['lib']}
read_verilog {os.path.abspath(netlist)}
link_design {top}
create_clock -name clk -period {clock_ns} [get_ports clk]
set_input_delay  [expr {clock_ns} * 0.2] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {clock_ns} * 0.2] -clock clk [all_outputs]
set_load 0.01 [all_outputs]
set_driving_cell -lib_cell sg13g2_buf_4 [delete_from_list [all_inputs] [get_ports clk]]
source {P['setrc']}
set_dont_use {{{' '.join(DONT_USE)}}}

{fp}
source {P['tracks']}
source {P['gconn']}
global_connect
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name grid -voltage_domains CORE
add_pdn_stripe -grid grid -layer Metal1 -width 0.44 -pitch 7.56 -offset 0 -followpins
add_pdn_stripe -grid grid -layer TopMetal1 -width 2.2 -pitch 37.8 -offset 6.0
add_pdn_connect -grid grid -layers {{Metal1 TopMetal1}}
pdngen
place_pins -hor_layers Metal3 -ver_layers Metal2 -min_distance 2

global_placement -density [expr min(0.95, {utilization} * 1.45 / 100.0 + 0.08)] -pad_left 1 -pad_right 1
estimate_parasitics -placement
repair_design
repair_tie_fanout -separation 2 sg13g2_tiehi/L_HI
repair_tie_fanout -separation 2 sg13g2_tielo/L_LO
detailed_placement
check_placement -verbose

clock_tree_synthesis -root_buf sg13g2_buf_8 -buf_list {{sg13g2_buf_4 sg13g2_buf_8}} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_clock_nets
repair_timing -setup -hold -hold_margin 0.05
detailed_placement
check_placement

set_global_routing_layer_adjustment Metal2-Metal5 0.05
set_routing_layers -signal Metal2-Metal5 -clock Metal2-Metal5
global_route -congestion_iterations 100 -allow_congestion -guide_file {outdir}/route.guide
estimate_parasitics -global_routing
repair_timing -setup -hold -hold_margin 0.03
detailed_placement
global_route -congestion_iterations 100 -allow_congestion
set_thread_count [expr max(1, [exec nproc])]
detailed_route -output_drc {outdir}/drc.rpt -bottom_routing_layer Metal2 -top_routing_layer Metal5 -verbose 0
filler_placement {{{' '.join(FILL)}}}
check_placement

estimate_parasitics -global_routing
puts "METRIC_BEGIN"
report_design_area
report_worst_slack -max
report_worst_slack -min
report_tns
puts "METRIC_END"
report_checks -path_delay max -format full_clock_expanded > {outdir}/timing_max.rpt
report_checks -path_delay min > {outdir}/timing_min.rpt
write_def {outdir}/final.def
write_verilog {outdir}/final.v
write_db {outdir}/final.odb
exit
"""
    open(f"{outdir}/flow.tcl", "w").write(tcl)
    with open(f"{outdir}/openroad.log", "w") as lg:
        r = subprocess.run([openroad, "-no_init", "-exit", f"{outdir}/flow.tcl"], stdout=lg,
                           stderr=subprocess.STDOUT, timeout=timeout)
    log = open(f"{outdir}/openroad.log").read()
    if r.returncode != 0 or "METRIC_END" not in log:
        errs = "\n".join(l for l in log.splitlines() if "ERROR" in l)[-3000:]
        raise RuntimeError(f"OpenROAD failed (see {outdir}/openroad.log):\n{errs or log[-3000:]}")
    met = log[log.index("METRIC_BEGIN"):log.index("METRIC_END")]
    res = {}
    m = re.search(r"Design area ([\d.]+) u\^2 (\d+)% utilization", met)
    if m:
        res["cell_area_um2"], res["utilization_pct"] = float(m.group(1)), int(m.group(2))
    sl = re.findall(r"worst slack (?:max |min )?(-?[\d.]+)", met)
    if len(sl) >= 2:
        res["setup_slack_ns"], res["hold_slack_ns"] = float(sl[0]), float(sl[1])
    m = re.search(r"tns (?:max )?(-?[\d.]+)", met)
    if m:
        res["tns_ns"] = float(m.group(1))
    drc = open(f"{outdir}/drc.rpt").read() if os.path.exists(f"{outdir}/drc.rpt") else ""
    res["drc_violations"] = drc.count("violation type")
    dm = re.search(r"DIEAREA \( 0 0 \) \( (\d+) (\d+) \)", open(f"{outdir}/final.def").read())
    if dm:
        dbu = 1000.0
        res["die_um"] = (int(dm.group(1)) / dbu, int(dm.group(2)) / dbu)
    res["def"] = f"{outdir}/final.def"
    res["odb"] = f"{outdir}/final.odb"
    res["netlist"] = f"{outdir}/final.v"
    return res


def gate_level_power(odb: str, netlist: str, tb: str, tb_top: str, workdir: str, n_inferences: int,
                     clock_ns: float, pdir: str = DEFAULT_PLATFORM, timeout: int = 4 * 3600) -> Dict:
    """Simulate the post-layout gate netlist on real inputs (re-checking it bit-exactly)
    and compute power from the recorded switching activity of every net."""
    P = platform_files(pdir)
    os.makedirs(workdir, exist_ok=True)
    workdir = os.path.abspath(workdir)
    cells_v = os.path.join(P["dir"], "sg13g2_stdcell_func.v")  # specify blocks stripped
    udp_v = os.path.join(P["dir"], "sg13g2_udp.v")
    exe = os.path.join(workdir, "gls.vvp")
    r = subprocess.run(["iverilog", "-g2012", "-DDUMP", "-o", exe, "-s", tb_top,
                        udp_v, cells_v, os.path.abspath(netlist), os.path.abspath(tb)],
                       cwd=workdir, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("gate-level compile failed:\n" + r.stderr[-3000:])
    r = subprocess.run(["vvp", "-n", exe], cwd=workdir, capture_output=True, text=True, timeout=timeout)
    m = re.search(r"RESULT vectors=(\d+) mismatches=(\d+)", r.stdout)
    res = dict(gls_vectors=int(m.group(1)) if m else 0, gls_mismatches=int(m.group(2)) if m else -1)
    vcd = os.path.join(workdir, "sim.vcd")
    t_end = 0
    with open(vcd, "rb") as f:
        f.seek(max(0, os.path.getsize(vcd) - 200000))
        for line in f.read().decode(errors="ignore").splitlines():
            if line.startswith("#"):
                t_end = int(line[1:])
    # tb timescale is 1ns/1ps -> VCD timestamps in ps
    duration_s = t_end * 1e-12
    tcl = f"""
read_db {os.path.abspath(odb)}
read_liberty {P['lib']}
create_clock -name clk -period {clock_ns} [get_ports clk]
set_propagated_clock [all_clocks]
source {P['setrc']}
estimate_parasitics -placement
if {{[llength [info commands read_vcd]]}} {{
  read_vcd -scope {tb_top}/dut {vcd}
}} else {{
  read_power_activities -scope {tb_top}/dut -vcd {vcd}
}}
puts "POWER_BEGIN"
report_power
puts "POWER_END"
exit
"""
    open(os.path.join(workdir, "power.tcl"), "w").write(tcl)
    openroad = _tool("openroad", "OPENROAD")
    r = subprocess.run([openroad, "-no_init", "-exit", os.path.join(workdir, "power.tcl")],
                       capture_output=True, text=True, timeout=timeout)
    out = r.stdout
    open(os.path.join(workdir, "power.log"), "w").write(out + r.stderr)
    m = re.search(r"^Total\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)", out, re.M)
    if m:
        pw = float(m.group(4))
        res.update(power_w=pw, leakage_w=float(m.group(3)), sim_duration_s=duration_s,
                   energy_per_inference_nj=pw * duration_s / max(n_inferences, 1) * 1e9)
    os.remove(vcd)
    return res


def write_gds(def_file: str, top: str, out_gds: str, pdir: str = DEFAULT_PLATFORM) -> str:
    """Merge the routed DEF with the standard-cell GDS into a final GDSII stream."""
    import klayout.db as db
    P = platform_files(pdir)
    tech = db.Technology()
    tech.load(P["lyt"])
    opt = tech.load_layout_options
    cfg = opt.lefdef_config
    cfg.map_file = P["map"]
    cfg.lef_files = [P["tech_lef"], P["sc_lef"]]
    cfg.read_lef_with_def = False
    ly = db.Layout()
    ly.read(def_file, opt)
    top_cell = ly.cell(top)
    # replace LEF abstracts by the real cell layouts
    cells = db.Layout()
    cells.read(P["gds"])
    missing = []
    for ci in list(top_cell.each_child_cell()):
        c = ly.cell(ci)
        src = cells.cell(c.name)
        if src is None:
            if not c.name.upper().startswith("VIA"):      # vias are generated from the DEF
                missing.append(c.name)
            continue
        c.clear()
        c.copy_tree(src)
    for c in [ly.cell(i) for i in range(ly.cells())]:
        if c is not None and c.cell_index() != top_cell.cell_index() and c.parent_cells() == 0:
            c.delete()
    if missing:
        print(f"[hardwire] warning: no GDS for cells {sorted(set(missing))}")
    ly.write(out_gds)
    return out_gds


def render_png(gds: str, out_png: str, pdir: str = DEFAULT_PLATFORM, width: int = 1400) -> Optional[str]:
    """Simple top-view rendering of the GDS (needs the klayout python module with lay support)."""
    try:
        import klayout.lay as lay
    except Exception:
        return None
    P = platform_files(pdir)
    lv = lay.LayoutView()
    lv.load_layout(gds, True)
    lyp = os.path.join(P["dir"], "sg13g2.lyp")
    if os.path.exists(lyp):
        lv.load_layer_props(lyp)
    lv.max_hier()
    lv.zoom_fit()
    lv.save_image(out_png, width, width)
    return out_png
