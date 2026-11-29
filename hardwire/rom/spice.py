"""Transistor-level characterization of the ROM read path with the IHP SG13G2 PSP models.

Runs VACASK (pip package `vacask`, OSDI models compiled from the PDK's Verilog-A with the
bundled OpenVAF-Reloaded) on testbenches generated from the same geometry as the layout:

  * bitline discharge: one selected cell pulls a precharged bitline that also carries the
    drains of every other programmed cell in the segment (worst case: all programmed);
  * precharge recovery: the PMOS pulls a fully discharged bitline back to VDD;
  * leakage droop: a precharged bitline with every cell off, floating for a cycle (hot, ff);
  * wordline: a poly line across all columns, driven from one end, loaded by every gate.

Environment: IHP_PDK (root of IHP-Open-PDK with libs.tech/vacask converted models) and
IHP_OSDI (directory with psp103.osdi / psp103_nqs.osdi).
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .layout import R

PDK = os.environ.get("IHP_PDK", "/home/claude/ext/ihp/ihp-sg13g2")
OSDI = os.environ.get("IHP_OSDI", "/home/claude/ext/osdi")
MODELS = os.path.join(PDK, "libs.tech", "vacask", "models")

# wire parasitics (IHP OpenROAD RC table and GatPoly sheet resistance; conservative)
M2_C_FF_PER_UM = 0.20      # dense bitline, both neighbours switching worst case
M2_R_OHM_PER_UM = 0.44
POLY_R_OHM_PER_SQ = 8.0
POLY_C_FF_PER_UM = 0.10    # field poly to substrate + neighbours (gate cap comes from the model)

_ready = False


def _run(net: str, step: float, stop: float, temp: float = 27.0, maxstep: float | None = None):
    import vacask as v
    import vacask._vacask as V
    from vacask.rawfile import rawread
    global _ready
    if not _ready:
        v.simulator.setup()
        _ready = True
    cwd = os.getcwd()
    d = tempfile.mkdtemp(prefix="romsim_")
    os.chdir(d)
    try:
        pt = v.ParserTables("top")
        if not v.Parser(pt).parseNetlistString(net):
            raise RuntimeError("netlist parse failed")
        st = V.status.Status()
        if not pt.verify(st):
            raise RuntimeError(st.message())
        c = v.Circuit(pt, None, st)
        c.setOption("temp", v.Value(float(temp)))
        if not c.elaborate([], status=st):
            raise RuntimeError(st.message())
        a = v.PTAnalysis("tr", "tran")
        ps = v.PTParameters()
        for p in [v.PV("step", step), v.PV("stop", stop)] + ([v.PV("maxstep", maxstep)] if maxstep else []):
            ps.add(p)
        a.add(ps)
        an = v.Analysis.create(a, c, st)
        if an is None:
            raise RuntimeError(st.message())
        ok = an.run(st)
        if not ok[0]:
            raise RuntimeError(st.message())
        r = rawread("tr.raw").get()
        return {k: np.array(r[k]) for k in r.names}
    finally:
        os.chdir(cwd)


def _head(corner):
    return f'''rom read characterization
load "{OSDI}/psp103.osdi"
load "{OSDI}/psp103_nqs.osdi"
load "resistor.osdi"
load "capacitor.osdi"
parameters swsoa=0
include "{MODELS}/cornerMOSlv.lib" section=mos_{corner}
model vs vsource
model r resistor
model c capacitor
ground 0
'''


def _cross(t, y, level, rising, after=0.0):
    m = t >= after
    t, y = t[m], y[m]
    idx = np.nonzero(y >= level)[0] if rising else np.nonzero(y <= level)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if i == 0:
        return t[0]
    return t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1])


def bitline_tb(rows, corner="tt", vdd=1.2, temp=27.0, programmed=None, seg=4, mode="discharge",
               t_cycle=20e-9, load_ff=6.0, rules=R):
    """Bitline with `programmed` drains attached (default: all rows); segments of RC wire."""
    r = rules
    n_prog = rows if programmed is None else programmed
    length = rows / 2 * r.pair_pitch + rows / 2 / r.tap_every * r.tap_h + 3.0
    cseg = M2_C_FF_PER_UM * length / seg
    rseg = M2_R_OHM_PER_UM * length / seg
    w, l = r.act_w, r.gate_l
    lines = [_head(corner), f"vdd (vdd 0) vs dc={vdd}"]
    # bitline nodes bl0 (precharge end) ... bl{seg} (far end, at the selected cell = worst case)
    for k in range(seg):
        lines.append(f"rw{k} (bl{k} bl{k+1}) r r={rseg:.4g}")
        lines.append(f"cw{k} (bl{k+1} 0) c c={cseg * 1e-15:.4g}")
    lines.append(f"cl (bl0 0) c c={load_ff * 1e-15:.4g}")        # route to the sampler + its input
    half = t_cycle / 2
    if mode == "discharge":
        # precharge in the first half cycle, wordline in the second
        lines.append(f'vpre (pre_n 0) vs type="pulse" val0=0 val1={vdd} delay={half - 0.2e-9} rise=50p fall=50p '
                     f'width={half} period={t_cycle}')
        lines.append(f'vwl (wl 0) vs type="pulse" val0=0 val1={vdd} delay={half} rise=100p fall=100p '
                     f'width={half - 0.4e-9} period={t_cycle}')
    elif mode == "precharge":
        # bitline starts discharged (selected cell on), then precharge turns on
        lines.append(f'vpre (pre_n 0) vs type="pulse" val0={vdd} val1=0 delay={half} rise=50p fall=50p '
                     f'width={half} period={t_cycle}')
        lines.append(f'vwl (wl 0) vs type="pulse" val0={vdd} val1=0 delay={half - 0.3e-9} rise=100p fall=100p '
                     f'width={half} period={t_cycle}')
    else:  # leakage: precharge then everything off
        lines.append(f'vpre (pre_n 0) vs type="pulse" val0=0 val1={vdd} delay={0.5e-9} rise=50p fall=50p '
                     f'width={t_cycle} period={2 * t_cycle}')
        lines.append("vwl (wl 0) vs dc=0")
    lines.append(f"xp (bl0 pre_n vdd vdd) sg13_lv_pmos w={w}u l={l}u ng=1")
    if mode == "leak":
        lines.append(f"xs (bl{seg} 0 0 0) sg13_lv_nmos w={w}u l={l}u ng=1 m={max(1, n_prog)}")
    else:
        lines.append(f"xs (bl{seg} wl 0 0) sg13_lv_nmos w={w}u l={l}u ng=1")
        if n_prog > 1:
            lines.append(f"xo (bl{seg // 2} 0 0 0) sg13_lv_nmos w={w}u l={l}u ng=1 m={n_prog - 1}")
    return "\n".join(lines) + "\n"


def char_bitline(rows, corner="tt", vdd=1.2, temp=27.0, t_cycle=20e-9):
    """Returns precharge, discharge and leakage figures (ns, V) for one bitline segment."""
    out = {}
    s = _run(bitline_tb(rows, corner, vdd, temp, mode="discharge", t_cycle=t_cycle), 20e-12, t_cycle, temp)
    t, bl, wl = s["time"], s["bl0"], s["wl"]
    half = t_cycle / 2
    t_wl = _cross(t, wl, vdd / 2, True, after=half - 0.1e-9)
    t_bl = _cross(t, bl, 0.3 * vdd, False, after=half - 0.1e-9)
    out["v_precharged"] = float(np.interp(half, t, bl))
    out["discharge_ns"] = None if t_bl is None else (t_bl - t_wl) * 1e9
    s = _run(bitline_tb(rows, corner, vdd, temp, mode="precharge", t_cycle=t_cycle), 20e-12, t_cycle, temp)
    t, bl, pre = s["time"], s["bl0"], s["pre_n"]
    t_p = _cross(t, pre, vdd / 2, False, after=half - 0.1e-9)
    t_up = _cross(t, bl, 0.9 * vdd, True, after=half - 0.1e-9)
    out["precharge_ns"] = None if t_up is None else (t_up - t_p) * 1e9
    s = _run(bitline_tb(rows, corner, vdd, temp, mode="leak", t_cycle=t_cycle), 50e-12, t_cycle + 1e-9, temp)
    t, bl = s["time"], s["bl0"]
    v0 = float(np.interp(1.0e-9 + 0.5e-9, t, bl))
    v1 = float(np.interp(t_cycle, t, bl))
    out["leak_droop_mV"] = (v0 - v1) * 1e3
    return out


def wordline_tb(cols, corner="tt", vdd=1.2, rules=R, seg=8):
    r = rules
    length = cols * r.col_pitch + 1.0
    rseg = POLY_R_OHM_PER_SQ * (length / seg) / r.gate_l
    cseg = POLY_C_FF_PER_UM * length / seg
    lines = [_head(corner), f"vdd (vdd 0) vs dc={vdd}",
             f'vin (in 0) vs type="pulse" val0={vdd} val1=0 delay=0.5n rise=50p fall=50p width=10n period=20n',
             # driver: a strong inverter (x4 standard-cell equivalent)
             f"xdp (w0 in vdd vdd) sg13_lv_pmos w=4.0u l=0.13u ng=4",
             f"xdn (w0 in 0 0) sg13_lv_nmos w=2.6u l=0.13u ng=4"]
    per = cols / seg
    for k in range(seg):
        lines.append(f"rp{k} (w{k} w{k+1}) r r={rseg:.4g}")
        lines.append(f"cp{k} (w{k+1} 0) c c={cseg * 1e-15:.4g}")
        # gates of this segment's cells (drains on a precharged-high dummy node)
        lines.append(f"xg{k} (vdd w{k+1} 0 0) sg13_lv_nmos w={r.act_w}u l={r.gate_l}u ng=1 m={per:g}")
    return "\n".join(lines) + "\n", seg


def char_wordline(cols, corner="tt", vdd=1.2, temp=27.0):
    net, seg = wordline_tb(cols, corner, vdd)
    s = _run(net, 10e-12, 6e-9, temp)
    t = s["time"]
    t_in = _cross(t, s["in"], vdd / 2, False)
    t_far = _cross(t, s[f"w{seg}"], 0.9 * vdd, True, after=t_in)
    return {"wl_delay_ns": None if t_far is None else (t_far - t_in) * 1e9}


CORNERS = [("tt", 1.20, 27.0), ("ss", 1.08, 125.0), ("ff", 1.32, -40.0)]


def report(rows_list=(64, 128, 256, 512), cols_list=(64, 128, 256)):
    res = {"bitline": [], "wordline": []}
    for rows in rows_list:
        for corner, vdd, temp in CORNERS:
            d = char_bitline(rows, corner, vdd, temp)
            d.update(rows=rows, corner=corner, vdd=vdd, temp=temp)
            res["bitline"].append(d)
        # worst leakage: fast corner, hot
        d = char_bitline(rows, "ff", 1.32, 125.0)
        d.update(rows=rows, corner="ff_hot", vdd=1.32, temp=125.0)
        res["bitline"].append(d)
    for cols in cols_list:
        for corner, vdd, temp in CORNERS:
            d = char_wordline(cols, corner, vdd, temp)
            d.update(cols=cols, corner=corner)
            res["wordline"].append(d)
    return res
