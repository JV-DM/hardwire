"""Bit-exact verification: generated testbench + Icarus Verilog runner."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import Dict, List

import numpy as np

from .quantize import QModel


def _hex_vec(vals, width):
    word = 0
    for i, v in enumerate(vals):
        word |= (int(v) & ((1 << width) - 1)) << (i * width)
    nd = (len(vals) * width + 3) // 4
    return f"{word:0{nd}x}"


def write_vectors(qm: QModel, xq: np.ndarray, outdir: str, meta: Dict):
    logits, cls = qm.forward_int(xq)
    LW = meta["logit_bits"]
    with open(os.path.join(outdir, "vec_x.hex"), "w") as f:
        f.writelines(_hex_vec(r, 8) + "\n" for r in xq)
    with open(os.path.join(outdir, "vec_logits.hex"), "w") as f:
        f.writelines(_hex_vec(r, LW) + "\n" for r in logits)
    with open(os.path.join(outdir, "vec_class.hex"), "w") as f:
        f.writelines(f"{int(c):x}\n" for c in cls)
    return len(xq)


def gen_core_tb(qm: QModel, meta: Dict, n_vec: int, core: str = "hw_core", stream: bool = False) -> str:
    n_in, n_out = qm.n_in, qm.n_out
    LW, CW = meta["logit_bits"], meta["class_bits"]
    prog = meta.get("prog_tables")
    t = [f"`timescale 1ns/1ps\nmodule tb;\n  reg clk = 0, rst_n = 0, in_valid = 0;\n"
         f"  reg [{n_in * 8 - 1}:0] x_flat = 0;\n  wire out_valid;\n  wire [{CW - 1}:0] class_idx;\n"
         f"  wire [{n_out * LW - 1}:0] logits_flat;\n"
         f"  reg [{n_in * 8 - 1}:0] VX [0:{n_vec - 1}];\n  reg [{n_out * LW - 1}:0] VL [0:{n_vec - 1}];\n"
         f"  reg [{CW - 1}:0] VC [0:{n_vec - 1}];\n"
         f"  integer i, errs = 0, got = 0, cyc = 0, t0 = 0, lat = 0;\n  always #5 clk = ~clk;\n"
         f"  always @(posedge clk) cyc <= cyc + 1;\n"]
    if prog:
        EW = max(1, (len(prog["ent"]) - 1).bit_length())
        NW = max(1, (len(prog["neu"]) - 1).bit_length())
        AWp = max(EW, NW)
        DWp = max(prog["ent_w"], prog["neu_w"])
        t.append(f"  reg prog_we = 0, prog_sel = 0;\n  reg [{AWp - 1}:0] prog_addr = 0;\n"
                 f"  reg [{DWp - 1}:0] prog_data = 0;\n"
                 f"  reg [{DWp - 1}:0] PE [0:{len(prog['ent']) - 1}];\n"
                 f"  reg [{DWp - 1}:0] PN [0:{len(prog['neu']) - 1}];\n")
        t.append(f"  {core} dut(.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .x_flat(x_flat),"
                 f" .out_valid(out_valid), .class_idx(class_idx), .logits_flat(logits_flat),"
                 f" .prog_we(prog_we), .prog_sel(prog_sel), .prog_addr(prog_addr), .prog_data(prog_data));\n")
    else:
        t.append(f"  {core} dut(.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .x_flat(x_flat),"
                 f" .out_valid(out_valid), .class_idx(class_idx), .logits_flat(logits_flat));\n")
    # checker
    t.append(f"  always @(posedge clk) if (out_valid) begin\n"
             f"    if (logits_flat !== VL[got] || class_idx !== VC[got]) begin\n"
             f"      errs = errs + 1;\n"
             f"      if (errs <= 5) $display(\"MISMATCH vec %0d: logits %h exp %h class %0d exp %0d\","
             f" got, logits_flat, VL[got], class_idx, VC[got]);\n    end\n"
             f"    if (got == 0) lat = cyc - t0;\n    got = got + 1;\n  end\n")
    t.append("  initial begin\n    $readmemh(\"vec_x.hex\", VX);\n    $readmemh(\"vec_logits.hex\", VL);\n"
             "    $readmemh(\"vec_class.hex\", VC);\n")
    if prog:
        t.append("    $readmemh(\"prog_ent.hex\", PE);\n    $readmemh(\"prog_neu.hex\", PN);\n")
    t.append("    repeat (3) @(posedge clk);\n    rst_n = 1;\n")
    if prog:
        t.append(f"    for (i = 0; i < {len(prog['ent'])}; i = i + 1) begin @(negedge clk); prog_we = 1;"
                 f" prog_sel = 0; prog_addr = i; prog_data = PE[i]; end\n"
                 f"    for (i = 0; i < {len(prog['neu'])}; i = i + 1) begin @(negedge clk); prog_we = 1;"
                 f" prog_sel = 1; prog_addr = i; prog_data = PN[i]; end\n"
                 f"    @(negedge clk); prog_we = 0;\n")
    if stream:
        t.append(f"    for (i = 0; i < {n_vec}; i = i + 1) begin\n"
                 f"      @(negedge clk); x_flat = VX[i]; in_valid = 1; if (i == 0) t0 = cyc;\n    end\n"
                 f"    @(negedge clk); in_valid = 0;\n"
                 f"    wait (got == {n_vec});\n")
    else:
        t.append(f"    for (i = 0; i < {n_vec}; i = i + 1) begin\n"
                 f"      @(negedge clk); x_flat = VX[i]; in_valid = 1; if (i == 0) t0 = cyc;\n"
                 f"      @(negedge clk); in_valid = 0;\n"
                 f"      wait (got == i + 1);\n    end\n")
    t.append(f"    #20;\n    $display(\"RESULT vectors=%0d mismatches=%0d latency_cycles=%0d total_cycles=%0d\","
             f" got, errs, lat, cyc - t0);\n    $finish;\n  end\n"
             f"  initial begin #({max(10_000_000, n_vec * (meta['latency'] + 10) * 20)}); "
             f"$display(\"RESULT TIMEOUT got=%0d\", got); $finish; end\nendmodule\n")
    return "".join(t)


def gen_tt_tb(qm: QModel, top: str, n_vec: int, busy_cycles: int) -> str:
    n_in = qm.n_in
    CW = max(1, (qm.n_out - 1).bit_length())
    return f"""`timescale 1ns/1ps
module tb_tt;
  reg clk = 0, rst_n = 0, ena = 1;
  reg [7:0] ui_in = 0, uio_in = 0;
  wire [7:0] uo_out, uio_out, uio_oe;
  {top} dut(.ui_in(ui_in), .uo_out(uo_out), .uio_in(uio_in), .uio_out(uio_out), .uio_oe(uio_oe),
            .ena(ena), .clk(clk), .rst_n(rst_n));
  always #5 clk = ~clk;
  reg [{n_in * 8 - 1}:0] VX [0:{n_vec - 1}];
  reg [{CW - 1}:0] VC [0:{n_vec - 1}];
  integer i, b, errs = 0;
  initial begin
    $readmemh("vec_x.hex", VX);
    $readmemh("vec_class.hex", VC);
`ifdef DUMP
    $dumpfile("sim.vcd"); $dumpvars(0, dut);
`endif
    repeat (3) @(posedge clk); rst_n = 1;
    for (i = 0; i < {n_vec}; i = i + 1) begin
      for (b = 0; b < {n_in}; b = b + 1) begin
        @(negedge clk); ui_in = VX[i][b*8 +: 8]; uio_in = 8'b0000_0001;   // load byte
      end
      @(negedge clk); uio_in = 8'b0000_0010;                               // start
      @(negedge clk); uio_in = 8'b0000_0000;
      wait (uio_out[7] == 1'b1);                                          // done
      @(negedge clk);
      if (uo_out[{CW - 1}:0] !== VC[i]) begin
        errs = errs + 1;
        if (errs <= 5) $display("MISMATCH vec %0d: class %0d exp %0d", i, uo_out, VC[i]);
      end
    end
    $display("RESULT vectors=%0d mismatches=%0d", {n_vec}, errs);
    $finish;
  end
  initial begin #({max(10_000_000, n_vec * (busy_cycles + n_in + 20) * 20)}); $display("RESULT TIMEOUT"); $finish; end
endmodule
"""


def run_iverilog(workdir: str, sources: List[str], top: str, timeout: int = 3600) -> Dict:
    iv = shutil.which("iverilog")
    if not iv:
        return {"ok": False, "error": "iverilog not installed"}
    workdir = os.path.abspath(workdir)
    exe = os.path.join(workdir, f"{top}.vvp")
    r = subprocess.run([iv, "-g2012", "-o", exe, "-s", top] + sources, cwd=workdir,
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        return {"ok": False, "error": r.stderr[-4000:]}
    r = subprocess.run(["vvp", "-n", exe], cwd=workdir, capture_output=True, text=True, timeout=timeout)
    out = r.stdout + r.stderr
    m = re.search(r"RESULT vectors=(\d+) mismatches=(\d+)(?: latency_cycles=(\d+) total_cycles=(\d+))?", out)
    if not m:
        return {"ok": False, "error": out[-4000:]}
    res = {"ok": int(m.group(2)) == 0, "vectors": int(m.group(1)), "mismatches": int(m.group(2)),
           "log": out[-2000:]}
    if m.group(3):
        res["latency_cycles"] = int(m.group(3))
        res["total_cycles"] = int(m.group(4))
    return res
