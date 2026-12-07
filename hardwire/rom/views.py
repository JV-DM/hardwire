"""Abstract views of an array macro for the chip flow: LEF (footprint, pins, obstructions),
Liberty (pin capacitances and read arcs from the VACASK characterization), blackbox Verilog
and a transistor-level SPICE netlist for LVS."""
from __future__ import annotations

from .layout import RomLayout, R
from . import spice as S


def lef(L: RomLayout) -> str:
    x0, y0, x1, y1 = L.bbox
    out = [f"VERSION 5.8 ;\nBUSBITCHARS \"[]\" ;\nDIVIDERCHAR \"/\" ;\n",
           f"MACRO {L.name}\n  CLASS BLOCK ;\n  ORIGIN {-x0:.3f} {-y0:.3f} ;\n  FOREIGN {L.name} {x0:.3f} {y0:.3f} ;\n"
           f"  SIZE {x1 - x0:.3f} BY {y1 - y0:.3f} ;\n  SYMMETRY X Y ;\n"]
    for name, layer, (a, b, c, d) in L.pins:
        use = "POWER" if name == "VDD" else "GROUND" if name == "VSS" else "SIGNAL"
        direction = "OUTPUT" if name.startswith("BL") else "INOUT" if use != "SIGNAL" else "INPUT"
        out.append(f"  PIN {name}\n    DIRECTION {direction} ;\n    USE {use} ;\n    PORT\n      LAYER {layer} ;\n"
                   f"        RECT {a:.3f} {b:.3f} {c:.3f} {d:.3f} ;\n    END\n  END {name}\n")
    from .layout import BL_PIN_H
    ax = getattr(L, "jog_x1", getattr(L, "array_x1", x1) + 0.1)    # array, stubs and jogs; pin ends stay open
    bl1 = max(b[2] for n, _, b in L.pins if n.startswith("BL["))
    out.append(f"  OBS\n    LAYER Metal1 ;\n      RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;\n"
               f"    LAYER Metal2 ;\n      RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1 - BL_PIN_H:.3f} ;\n"
               # beside the bitline pins: power stacks on the left, wordline landing pads on the right
               f"      RECT {x0:.3f} {y1 - BL_PIN_H:.3f} {-0.40:.3f} {y1:.3f} ;\n"
               f"      RECT {getattr(L, 'array_x1', bl1) + 0.25:.3f} {y1 - BL_PIN_H:.3f} {x1:.3f} {y1:.3f} ;\n"
               f"    LAYER Metal3 ;\n      RECT {x0:.3f} {y0:.3f} {ax:.3f} {y1:.3f} ;\n  END\nEND {L.name}\n\nEND LIBRARY\n")
    return "".join(out)


def liberty(L: RomLayout, char: dict, corner="tt") -> str:
    """Read arcs: WL rise -> BL fall (discharge), PRE_N fall -> BL rise (precharge)."""
    rows, cols = L.nrows, L.ncols
    bl = min((d for d in char["bitline"] if d["corner"] == corner), key=lambda d: abs(d["rows"] - rows))
    wl = min((d for d in char["wordline"] if d["corner"] == corner), key=lambda d: abs(d["cols"] - cols))
    cg = 0.30 * 0.13 * 10.0 * 1e-3       # ~10 fF/um^2 gate oxide -> pF per cell
    c_wl = cols * cg + S.POLY_C_FF_PER_UM * cols * R.col_pitch * 1e-3
    c_pre = cols * cg
    t_dis = (bl["discharge_ns"] or 0) + (wl["wl_delay_ns"] or 0)
    t_pre = bl["precharge_ns"] or 0
    pins = [f"""    pin(PRE_N) {{ direction : input; capacitance : {c_pre:.4f}; }}"""]
    pins.append(f"""    bus(WL) {{ bus_type : wl_bus; direction : input; capacitance : {c_wl:.4f}; }}""")
    pins.append(f"""    bus(BL) {{ bus_type : bl_bus; direction : output;
      timing() {{ related_bus_pins : "WL"; timing_sense : negative_unate;
        cell_fall(scalar) {{ values("{t_dis:.3f}"); }} fall_transition(scalar) {{ values("{t_dis:.3f}"); }} }}
      timing() {{ related_pin : "PRE_N"; timing_sense : negative_unate;
        cell_rise(scalar) {{ values("{t_pre:.3f}"); }} rise_transition(scalar) {{ values("{t_pre:.3f}"); }} }}
    }}""")
    return f"""library({L.name}_{corner}) {{
  delay_model : table_lookup;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  time_unit : "1ns"; capacitive_load_unit(1, pf); voltage_unit : "1V"; current_unit : "1mA";
  nom_voltage : {dict(tt=1.2, ss=1.08, ff=1.32)[corner]}; nom_temperature : {dict(tt=27, ss=125, ff=-40)[corner]};
  type(wl_bus) {{ base_type : array; data_type : bit; bit_width : {rows}; bit_from : {rows - 1}; bit_to : 0; }}
  type(bl_bus) {{ base_type : array; data_type : bit; bit_width : {cols}; bit_from : {cols - 1}; bit_to : 0; }}
  cell({L.name}) {{
    area : {L.area_um2():.3f};
    dont_use : true; dont_touch : true;
{chr(10).join(pins)}
  }}
}}
"""


def blackbox(L: RomLayout) -> str:
    return (f"(* blackbox *)\nmodule {L.name}(input wire PRE_N, input wire [{L.nrows - 1}:0] WL, "
            f"output wire [{L.ncols - 1}:0] BL);\nendmodule\n")


def lvs_netlist(L: RomLayout) -> str:
    """Transistor netlist the layout must match: one NMOS per programmed cell; unprogrammed
    cells are transistors whose drain is a dangling net (the via is absent)."""
    w, l = R.act_w, R.gate_l
    out = [f".SUBCKT {L.name} PRE_N " + " ".join(f"WL[{r}]" for r in range(L.nrows)) + " "
           + " ".join(f"BL[{c}]" for c in range(L.ncols)) + " VDD VSS"]
    for c in range(L.ncols):
        out.append(f"MP{c} BL[{c}] PRE_N VDD VDD sg13_lv_pmos W={w}u L={l}u ng=1")
        for r in range(L.nrows):
            d = f"BL[{c}]" if L.bits[r][c] else f"nd_{r}_{c}"
            out.append(f"MN{r}_{c} {d} WL[{r}] VSS VSS sg13_lv_nmos W={w}u L={l}u ng=1")
    out.append(f".ENDS {L.name}")
    return "\n".join(out) + "\n"
