"""Shared partial sums must compute exactly W @ x, in Python and in the generated Verilog."""
import os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire import cse


def test_exact_python():
    rng = np.random.default_rng(0)
    for shape, vals in [((20, 16), [-1, 0, 1]), ((48, 40), [-1, 0, 0, 1]), ((24, 20), list(range(-7, 8))),
                        ((16, 16), list(range(-127, 128)))]:
        W = rng.choice(vals, size=shape)
        r = cse.optimize(W)
        assert r.adds_after <= r.adds_before
        for x in rng.integers(-2048, 2048, size=(30, shape[1])):
            assert np.array_equal(cse.evaluate(r, x), W @ x)
        print(shape, "adds", r.adds_before, "->", r.adds_after)


def test_exact_verilog():
    rng = np.random.default_rng(1)
    W = rng.choice([-1, 0, 0, 1], size=(40, 32))
    AB = 12
    with tempfile.TemporaryDirectory() as d:
        for use in (False, True):
            v, meta = cse.gen_matrix_block(W, "blk", AB, use)
            open(os.path.join(d, "blk.v"), "w").write(v)
            X = rng.integers(-2048, 2048, size=(64, 32))
            Y = X @ W.T
            OW = meta["out_bits"]
            hx = lambda r, w: format(sum((int(x) & ((1 << w) - 1)) << (i * w) for i, x in enumerate(r)), "x")
            open(os.path.join(d, "x.hex"), "w").writelines(hx(r, AB) + "\n" for r in X)
            open(os.path.join(d, "y.hex"), "w").writelines(hx(r, OW) + "\n" for r in Y)
            open(os.path.join(d, "tb.v"), "w").write(
                f"module tb; reg clk=0; reg [{32 * AB - 1}:0] x; wire [{40 * OW - 1}:0] y; blk d(.clk(clk),.x_in(x),.y_out(y));\n"
                f"reg [{32 * AB - 1}:0] X[0:63]; reg [{40 * OW - 1}:0] Y[0:63]; integer i,e=0;\n"
                f"initial begin $readmemh(\"x.hex\",X); $readmemh(\"y.hex\",Y);\n"
                f"for(i=0;i<64;i=i+1) begin x=X[i]; #1 clk=1; #1 clk=0; #1 clk=1; #1 clk=0; if(y!==Y[i]) e=e+1; end\n"
                f"$display(\"RES %0d\",e); $finish; end endmodule\n")
            subprocess.run(["iverilog", "-g2012", "-o", "t.vvp", "tb.v", "blk.v"], cwd=d, check=True)
            out = subprocess.run(["vvp", "-n", "t.vvp"], cwd=d, capture_output=True, text=True).stdout
            assert "RES 0" in out, out
            print("verilog", "shared" if use else "plain", "adds", meta["adds_after"], "exact")


if __name__ == "__main__":
    test_exact_python()
    test_exact_verilog()
    print("OK")
