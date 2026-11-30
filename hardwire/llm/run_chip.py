"""Compile a llama2.c model into the LLM engine and run text generation on the
simulated chip (RTL), checking every token and logit against the golden model.

    python -m hardwire.llm.run_chip model.bin tokenizer.bin -o build_llm --prompt "Once" --steps 64
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np

from .compiler import compile_llm, write_images
from .engine_rtl import gen_engine
from .intmodel import IntLlama, Params
from .model import FloatLlama, Tokenizer, generate, load_llama2c, load_model

TB = r"""
`timescale 1ns/1ps
module tb;
  reg clk = 0, rst_n = 0, start = 0;
  reg  [@TOKW@-1:0] tok_in = 0;
  reg  [@POSW@-1:0] pos_in = 0;
  wire done, busy;
  wire [@TOKW@-1:0] tok_out;
  wire signed [47:0] best_logit;
  llm_chip #(.MEMDIR("./")) dut(.clk(clk), .rst_n(rst_n), .start(start), .tok_in(tok_in), .pos_in(pos_in),
                                .done(done), .tok_out(tok_out), .best_logit(best_logit), .busy(busy),
                                .x_in('0), .x_out(), .a_in('0), .a_out(), .best_in(48'sd0), .besti_in('0));
  always #5 clk = ~clk;
  reg [@TOKW@-1:0] prompt [0:@PLEN@-1];
  integer pos, f, cyc = 0, t0;
  reg [@TOKW@-1:0] cur;
  always @(posedge clk) cyc <= cyc + 1;
  initial begin
    $readmemh("prompt.hex", prompt);
    f = $fopen("chip_out.txt", "w");
    repeat (3) @(posedge clk); rst_n = 1;
    cur = prompt[0];
    for (pos = 0; pos < @STEPS@; pos = pos + 1) begin
      @(negedge clk); tok_in = cur; pos_in = pos; start = 1; t0 = cyc;
      @(negedge clk); start = 0;
      wait (done == 1'b1);
      @(negedge clk);
      $fwrite(f, "%0d %0d %0d %0d\n", pos, tok_out, best_logit, cyc - t0);
      $fflush(f);
      if (pos < @PLEN@ - 1) cur = prompt[pos + 1];
      else begin
        cur = tok_out;
        if (tok_out == @STOP@) pos = @STEPS@;    // end token (llama2.c: BOS) ends the story, like run.c
      end
    end
    $fclose(f);
    $display("SIM DONE cycles=%0d", cyc);
    $finish;
  end
endmodule
"""


def build(model_bin, tok_bin, out, params=Params(), nb=1, ap=1, wpc=1, ppc=1, rr=1, context=None):
    W = load_model(model_bin)
    if context:                       # a shorter KV cache: the chip serves at most `context` tokens
        W.cfg.seq_len = min(context, W.cfg.seq_len)
    T = Tokenizer(tok_bin, W.cfg.vocab_size)
    calib = [[T.bos], T.encode("Tom and"), T.encode("The dog")]
    q = IntLlama(W, calib, params)
    im = compile_llm(q, nb=nb, ap=ap, wpc=wpc, ppc=ppc, rr=rr)
    os.makedirs(out, exist_ok=True)
    write_images(im, out)
    open(os.path.join(out, "llm_engine.v"), "w").write(gen_engine(im.params))
    return W, T, q, im


def golden_run(q, prompt, steps, stop=1):
    """Same loop as the testbench: returns (pos, argmax, best logit)."""
    q.reset()
    rows, cur = [], prompt[0]
    for pos in range(steps):
        lg = q.step(cur, pos)
        a = int(np.argmax(lg))
        rows.append((pos, a, int(lg[a])))
        if pos < len(prompt) - 1:
            cur = prompt[pos + 1]
        else:
            cur = a
            if a == stop:
                break
    return rows


def simulate(out, im, prompt, steps, sim="verilator", timeout=6 * 3600, mask_rom=False, stop=1):
    """mask_rom=True replaces the behavioural weight ROMs by the generated mask-ROM banks
    (switch-level array models + their decode/precharge/sampling periphery)."""
    extra, defs = [], []
    if mask_rom:
        from ..rom.emit import emit
        e = emit(im, os.path.join(out, "rom"), gds=False)
        extra = [os.path.relpath(f, out) for f in e["files"]]
        defs = ["-DMASK_ROM"]
    tokw = max(1, (im.params["VOCAB"] - 1).bit_length())
    posw = max(1, (im.params["SEQ"] - 1).bit_length())
    tb = TB.replace("@TOKW@", str(tokw)).replace("@POSW@", str(posw)).replace("@PLEN@", str(len(prompt))).replace("@STOP@", str(stop)) \
        .replace("@STEPS@", str(steps))
    open(os.path.join(out, "tb_llm.v"), "w").write(tb)
    with open(os.path.join(out, "prompt.hex"), "w") as f:
        f.writelines(f"{t:x}\n" for t in prompt)
    if os.path.exists(os.path.join(out, "chip_out.txt")):
        os.remove(os.path.join(out, "chip_out.txt"))
    t0 = time.time()
    if sim == "verilator" and shutil.which("verilator"):
        # the switch-level ROM models make large C++: build them serially with light optimisation
        heavy = ["-j", "1", "--output-split", "4000", "-CFLAGS", "-O1"] if mask_rom else ["-j", "2", "-O3"]
        cmd = ["verilator", "--binary", *heavy, "--top-module", "tb", "-Wno-fatal", "-Wno-lint",
               "-Wno-style", "--x-initial", "fast", "--unroll-count", "65536", "--unroll-stmts", "1000000", *defs, "tb_llm.v", "llm_engine.v", *extra, "-o", "simv"]
        r = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError("verilator build failed:\n" + r.stderr[-4000:])
        r = subprocess.run(["./obj_dir/simv"], cwd=out, capture_output=True, text=True, timeout=timeout)
    else:
        r = subprocess.run(["iverilog", "-g2012", *defs, "-o", "simv.vvp", "-s", "tb", "tb_llm.v", "llm_engine.v", *extra],
                           cwd=out, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError("iverilog failed:\n" + r.stderr[-4000:])
        r = subprocess.run(["vvp", "-n", "simv.vvp"], cwd=out, capture_output=True, text=True, timeout=timeout)
    if "SIM DONE" not in r.stdout:
        raise RuntimeError("simulation failed:\n" + (r.stdout + r.stderr)[-4000:])
    rows = [tuple(int(v) for v in l.split()) for l in open(os.path.join(out, "chip_out.txt")) if l.strip()]
    return rows, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tokenizer")
    ap.add_argument("-o", "--out", default="build_llm")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--sim", default="verilator", choices=["verilator", "iverilog"])
    ap.add_argument("--wbits", type=int, default=8, help="transformer weight bits (2 = ternary)")
    ap.add_argument("--banks", type=int, default=1, help="weight-ROM banks, each with an 8-lane MAC")
    ap.add_argument("--heads", type=int, default=1, help="attention heads processed in parallel")
    ap.add_argument("--wpc", type=int, default=1, help="attention words (8 values) per head per cycle")
    ap.add_argument("--ppc", type=int, default=1, help="attention past positions per cycle")
    ap.add_argument("--rows", type=int, default=1, help="activation rows (8 values) per cycle: lanes = 8 x rows")
    ap.add_argument("--mask-rom", action="store_true", help="simulate with the generated mask-ROM banks")
    args = ap.parse_args(argv)
    W, T, q, im = build(args.model, args.tokenizer, args.out, Params(WB=args.wbits), nb=args.banks, ap=args.heads, wpc=args.wpc, ppc=args.ppc, rr=args.rows)
    prompt = T.encode(args.prompt) if args.prompt else [T.bos]
    print(f"[hardwire-llm] banks={args.banks} heads-in-parallel={args.heads}")
    print(f"[hardwire-llm] {W.n_params()} parameters, program {len(im.prog)} instructions, "
          f"weight ROM {im.stats['weight_rom_bits'] / 1e6:.2f} Mbit")
    gold = golden_run(q, prompt, args.steps, stop=T.eos)
    chip, dt = simulate(args.out, im, prompt, args.steps, args.sim, mask_rom=args.mask_rom, stop=T.eos)
    mism = [(g, c) for g, c in zip(gold, chip) if g != c[:3]]
    n = min(len(gold), len(chip))
    gen = [c[1] for c in chip]
    text = T.decode(prompt[1:] + gen[len(prompt) - 1:]) if len(prompt) > 1 else T.decode(gen)
    fl = generate(FloatLlama(W), prompt, args.steps, stop=T.eos)
    cycles = [c[3] for c in chip]
    res = dict(tokens=len(chip), golden_tokens=len(gold), mismatches=len(mism) + abs(len(gold) - len(chip)),
               first_mismatch=mism[0] if mism else None, sim_seconds=round(dt, 1),
               cycles_per_token_min=min(cycles), cycles_per_token_max=max(cycles),
               cycles_per_token_mean=float(np.mean(cycles)), chip_text=text,
               float_text=T.decode(fl), stats=im.stats)
    json.dump(res, open(os.path.join(args.out, "chip_run.json"), "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("stats",)}, indent=2, default=str))
    return 0 if res["mismatches"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
