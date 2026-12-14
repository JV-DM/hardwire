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


TB_ECC = """`timescale 1ns/1ps
module tb; reg clk=0; reg [{aw}:0] a=0; wire [{w}:0] q; wire ce, ue; reg [{w}:0] mem[0:{n}]; reg [1:0] kind[0:{n}];
 {name} dut(.clk(clk),.a(a),.q(q),.ce(ce),.ue(ue)); integer i, err=0, nce=0, nue=0, badflag=0;
 always #5 clk=~clk;
 initial begin $readmemh("{name}.hex", mem); $readmemh("{name}_kind.hex", kind); a = 0;
  for (i=0;i<={n};i=i+1) begin @(posedge clk); #1;
    if (kind[i] != 2 && q!==mem[i]) err=err+1;
    if (ce) nce=nce+1; if (ue) nue=nue+1;
    if (ce !== (kind[i]==1) || ue !== (kind[i]==2)) badflag=badflag+1;
    a = (i+1)%({n}+1); end
  $display("ERRORS %0d CE %0d UE %0d BADFLAG %0d", err, nce, nue, badflag); $finish; end
endmodule
"""


def check_ecc(words, width, seed):
    """ECC bank: single-bit defects (one per word, anywhere in data or check bits) read back
    corrected with ce; two defects in one code word raise ue"""
    random.seed(seed)
    img = [random.getrandbits(width) for _ in range(words)]
    sw = bank.ecc_width(width)
    kind = [0] * words
    flips = []
    for w in random.sample(range(words), words // 3):
        kind[w] = 1
        flips.append((w, random.randrange(sw)))
    chunk0 = bank.ecc_chunks(width)[0]
    for w in random.sample([w for w in range(words) if not kind[w]], 3):
        kind[w] = 2
        a, b = random.sample(range(chunk0[1]), 2)           # two data bits of the first code word
        flips += [(w, chunk0[0] + a), (w, chunk0[0] + b)]
    d = tempfile.mkdtemp(prefix="romecc_")
    name = f"e{words}x{width}"
    bank.build(img, width, name, d, seg_rows=128, gds=False, ecc=True, flips=flips)
    open(os.path.join(d, name + ".hex"), "w").write("".join(f"{v:x}\n" for v in img))
    open(os.path.join(d, name + "_kind.hex"), "w").write("".join(f"{k:x}\n" for k in kind))
    aw = max(1, (words - 1).bit_length())
    open(os.path.join(d, "tb.v"), "w").write(TB_ECC.format(aw=aw - 1, w=width - 1, n=words - 1, name=name))
    subprocess.run(["iverilog", "-g2012", "-o", "s.vvp", "tb.v", name + ".v"], cwd=d, check=True)
    out = subprocess.run(["vvp", "-n", "s.vvp"], cwd=d, capture_output=True, text=True).stdout
    v = out.split("ERRORS")[1].split()
    err, nce, nue, bad = int(v[0]), int(v[2]), int(v[4]), int(v[6])
    ok = err == 0 and bad == 0 and nce == sum(k == 1 for k in kind) and nue == 3
    print(f"ECC bank {words}x{width} (+{sw - width} check bits): {sum(k == 1 for k in kind)} single defects "
          f"corrected, {nue} double defects flagged: {'OK' if ok else f'FAIL {out.strip()}'}")
    return ok


def main():
    ok = all([check_bank(1000, 32, 256, 1), check_bank(300, 8, 64, 2), check_bank(4096, 64, 256, 3),
              check_bank(77, 24, 256, 4), check_ecc(500, 32, 5), check_ecc(300, 150, 6)])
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
