"""Mask-ROM generator checks: generated banks (switch-level array model + periphery) read back
their images exactly with one-cycle latency, and the layout views build for several shapes.

    python tests/test_rom.py
"""
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.rom import bank, views                     # noqa: E402
from hardwire.rom.layout import RomLayout                # noqa: E402

TB = """`timescale 1ns/1ps
module tb; reg clk=0; reg [{aw}:0] a=0; wire [{w}:0] q; reg [{w}:0] mem[0:{n}];
 {name} dut(.clk(clk),.a(a),.q(q)); integer i, err=0;
 always #5 clk=~clk;
 initial begin $readmemh("{name}.hex", mem); a = 0;
  for (i=0;i<={n};i=i+1) begin @(posedge clk); #1;
    if (q!==mem[i]) err=err+1;
    a = (i+1)%({n}+1); end
  $display("ERRORS %0d", err); $finish; end
endmodule
"""


def check_bank(words, width, seg_rows, seed):
    random.seed(seed)
    img = [random.getrandbits(width) for _ in range(words)]
    d = tempfile.mkdtemp(prefix="romtest_")
    name = f"t{words}x{width}"
    r = bank.build(img, width, name, d, seg_rows=seg_rows, gds=False)
    open(os.path.join(d, name + ".hex"), "w").write("".join(f"{v:x}\n" for v in img))
    aw = max(1, (words - 1).bit_length())
    open(os.path.join(d, "tb.v"), "w").write(TB.format(aw=aw - 1, w=width - 1, n=words - 1, name=name))
    subprocess.run(["iverilog", "-g2012", "-o", "s.vvp", "tb.v", name + ".v"], cwd=d, check=True)
    out = subprocess.run(["vvp", "-n", "s.vvp"], cwd=d, capture_output=True, text=True).stdout
    err = int(out.split("ERRORS")[1].split()[0])
    print(f"bank {words}x{width} ({r['plan']}): {'OK' if err == 0 else f'{err} wrong words'}")
    return err == 0


def main():
    ok = all([check_bank(1000, 32, 256, 1), check_bank(300, 8, 64, 2), check_bank(4096, 64, 256, 3),
              check_bank(77, 24, 256, 4)])
    for rows, cols in ((64, 16), (256, 64)):
        bits = [[random.randint(0, 1) for _ in range(cols)] for _ in range(rows)]
        L = RomLayout(bits, f"m{rows}x{cols}").build()
        assert len([p for p in L.pins if p[0].startswith("WL")]) == rows
        assert "MACRO" in views.lef(L) and views.lvs_netlist(L).count("sg13_lv_nmos") == rows * cols
        print(f"layout {rows}x{cols}: {L.area_um2() / rows / cols:.3f} um^2/bit")
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
