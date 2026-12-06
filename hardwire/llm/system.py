"""Multi-die systems: one model split over several dies, each with its own engine and ROM slice.

    hardwire system MODEL TOKENIZER -o DIR --dies 4            # split evenly by weights
    hardwire system MODEL TOKENIZER -o DIR --node n3 --wbits 2  # split as `hardwire plan` packs it

A die runs a list of work items (see compiler.compile_llm): the embedding, attention blocks,
FFN / expert layers (or a contiguous range of one layer's experts) and classifier rows. Between
dies travel the residual x, at most one activation vector (the normalized FFN input when an
expert layer continues on the next die, or the final-normalized x when the classifier does) and
the best logit so far. Weights never move.

Everything is verified like a single chip: the dies are generated as separate RTL modules,
wired into one system and simulated together; every token and logit must equal the integer
model, and every die's cycle count must equal the instruction-level cycle model
(`program_cycles`), which also accounts for expert slots skipped because the chosen expert
lives on another die.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from typing import Dict, List

import numpy as np

from .compiler import FIELDS, OP, MODE, XIN_ACT, XIN_BEST, XIN_X, compile_llm, write_images
from .engine_rtl import gen_engine
from .intmodel import IntLlama, Params
from .model import Tokenizer, load_model


# ------------------------------------------------------------------ instruction-level cycle model
def unpack(word: int) -> Dict[str, int]:
    out, off = {}, 0
    for name, w in FIELDS:
        out[name] = (word >> off) & ((1 << w) - 1)
        off += w
    return out


def program_cycles(im, pos: int, sels: Dict[int, List[int]] = None, tok: int = None) -> int:
    """cycles of one token at position pos, from the program itself (matches the RTL state machine).
    sels: the experts chosen in each expert layer (ascending), needed when this die holds only part of
    an expert layer: slots whose expert lives elsewhere cost one cycle each. tok: the input token
    (an embedding split over dies is skipped on the dies that do not hold its row)."""
    P = im.params
    R, NB, NE, TOPK = P["R"], P["NB"], P["NE"], P["TOPK"]
    RT = 8 * R
    vec = lambda n: -(-n // RT)
    HW, HS, AP, WPC, PPC, NPASS = P["HW"], P["HS"], P["AP"], P["WPC"], P["PPC"], P["NPASS"]
    ng, gsz, tkg = P.get("NGRP", 1), NE // P.get("NGRP", 1), P.get("TKG", 1)
    divide = (not P.get("RSIG", 0)) or P.get("RNORM", 1)
    t, rng, sel = 0, (0, NE), None
    for word, text in zip(im.prog, im.prog_text):
        f = unpack(word)
        op = f["op"]
        if op == OP["EMBED"] and tok is not None and not (f["b"] <= tok < (f["e"] or 1 << 30)):
            t += 1
            continue
        if op in (OP["MATVEC"], OP["SILU"]) and f["l"] and sel is not None:
            e = sel[f["l"] - 1]
            if not (rng[0] <= e < rng[1]):
                t += 1
                continue
        t += 1                                   # fetch
        if op == OP["EMBED"]:
            t += vec(f["n"])
        elif op == OP["XIN"]:
            t += vec(P["DIM"])
        elif op == OP["NORM"]:
            t += vec(f["n"] if f["mode"] == MODE["ASRC"] else P["DIM"]) + 1 + vec(f["n"])
        elif op in (OP["MATVEC"], OP["ROUTE"]):
            t += -(-f["n"] // NB) * f["cw"] + 1
            if op == OP["ROUTE"]:
                rng = (f["b"], f["e"] or NE)
                lm = re.match(r"L(\d+) ", text)
                sel = (sels or {}).get(int(lm.group(1))) if lm else None
                if ng > 1:
                    t += ng * vec(gsz) + tkg
                t += TOPK * vec(NE) + vec(NE) + TOPK + (32 if divide else 0)
        elif op in (OP["ROPE"], OP["SILU"]):
            t += vec(f["n"])
        elif op == OP["KVSTORE"]:
            t += P["KSL"]
        elif op == OP["ATTN"]:
            kvw = P.get("KVW") or [P["SEQ"]]
            n = min(pos + 1, kvw[f["l"]] if f["l"] < len(kvw) else kvw[0])    # positions in this layer's window
            t += NPASS * (2 * -(-AP * HW // R) + 2 * -(-n // PPC) * -(-HW // WPC) + 32)
        elif op == OP["END"]:
            t += 2
    return t


# ------------------------------------------------------------------ partitioning
def whole_model_items(c, V):
    items = [("embed",)]
    for l in range(c.n_layers):
        items += [("attn", l), ("ffn", l, 0, None, True)]
    return items + [("head", 0, V, True)]


def split_evenly(q: IntLlama, n_dies: int) -> List[list]:
    """cut the model into n_dies parts of about equal weight bits, splitting expert layers by expert
    ranges and the classifier by rows where a cut falls inside them (the way `hardwire plan` packs)"""
    c = q.c
    units = [(("embed",), q.EMB.size)]
    for l, L in enumerate(q.layers):
        att = sum(L[k]["W"].size for k in ("wq", "wk", "wv", "wo", "wqa", "wqn", "wkva") if k in L)
        att += sum(m["W"].size for k in ("wqpe", "wuk", "wuv") for m in L.get(k, []))
        units.append((("attn", l), att))
        if L["moe"]:
            sh = sum(E[k]["W"].size for E in L["shared"] for k in ("w1", "w2", "w3")) + L["wr"]["W"].size
            per = sum(L["experts"][0][k]["W"].size for k in ("w1", "w2", "w3"))
            units.append((("moe", l, sh, per), sh + per * c.n_experts))
        else:
            units.append((("ffn", l, 0, None, True), sum(L[k]["W"].size for k in ("w1", "w2", "w3"))))
    V = q.WCLS.shape[0]
    units.append((("headrows", V, q.WCLS.shape[1]), q.WCLS.size))
    total = sum(u[1] for u in units)
    cap = total / n_dies
    dies, cur, used = [], [], 0.0

    def close():
        nonlocal cur, used
        dies.append(cur)
        cur, used = [], 0.0

    for it, w in units:
        if it[0] == "moe":
            _, l, sh, per = it
            lo, first = 0, True
            used += sh
            while lo < c.n_experts:
                room = int((cap - used) // per) if len(dies) < n_dies - 1 else c.n_experts
                n = max(1, min(c.n_experts - lo, room))
                if room < 1 and cur:
                    close()
                    continue
                cur.append(("ffn", l, lo, lo + n, first))
                used += per * n
                lo, first = lo + n, False
                if lo < c.n_experts:
                    close()
            continue
        if it[0] == "headrows":
            _, V, d = it
            lo, first = 0, True
            while lo < V:
                room = int((cap - used) // d) if len(dies) < n_dies - 1 else V
                n = max(8, min(V - lo, room))
                if room < 8 and cur:
                    close()
                    continue
                cur.append(("head", lo, min(V, lo + n), first))
                used += d * n
                lo, first = min(V, lo + n), False
                if lo < V:
                    close()
            continue
        if used + w > cap * 1.05 and cur and len(dies) < n_dies - 1:
            close()
        cur.append(it)
        used += w
    if cur:
        dies.append(cur)
    return dies


def items_from_plan(plan, c, V) -> List[list]:
    """die work items from a `hardwire plan` result (multichip.plan)"""
    out = []
    for d in plan.dies:
        items = []
        for name, part in d.parts:
            if name in ("embedding",):
                items.append(("embed",) if part is None else ("embed", part[1], part[2]))
            elif name in ("classifier", "embedding+classifier"):
                lo, hi = (0, V) if part is None else part[1:]
                items.append(("head", lo, hi, lo == 0))
            else:
                l, kind = int(name[1:].split(".")[0]), name.split(".")[1]
                if kind == "attn":
                    if part is not None:
                        raise SystemExit(f"{name} is split by rows across dies: the system builder needs whole "
                                         "attention blocks (allow larger dies)")
                    items.append(("attn", l))
                elif part is None:
                    items.append(("ffn", l, 0, None, True))
                elif part[0] == "experts":
                    items.append(("ffn", l, part[1], part[2], part[1] == 0))
                else:
                    raise SystemExit(f"{name} is split by rows across dies: not supported by the system builder")
        out.append(items)
    if not any(it[0] == "embed" for d_ in out for it in d_):   # tied table placed with the classifier: copy it
        out[0].insert(0, ("embed",))
    return [d for d in out if d]


# ------------------------------------------------------------------ RTL
def rename(verilog: str, prefix: str) -> str:
    return re.sub(r"\bllm_(engine|mems|chip|wrom|crom|rqrom)\b", lambda m: f"{prefix}_{m.group(1)}", verilog)


SYS_TB = r"""
`timescale 1ns/1ps
module tb;
  reg clk = 0, rst_n = 0;
  reg  [@TOKW@-1:0] tok_in = 0;
  reg  [@POSW@-1:0] pos_in = 0;
  always #5 clk = ~clk;
@DIES@
  reg [@TOKW@-1:0] prompt [0:@PLEN@-1];
  integer pos, f, cyc = 0, t0;
  reg [@TOKW@-1:0] cur;
  always @(posedge clk) cyc <= cyc + 1;
  initial begin
    $readmemh("prompt.hex", prompt);
    f = $fopen("system_out.txt", "w");
    repeat (3) @(posedge clk); rst_n = 1;
    cur = prompt[0];
    for (pos = 0; pos < @STEPS@; pos = pos + 1) begin
      @(negedge clk); tok_in = cur; pos_in = pos;
      $fwrite(f, "%0d", pos);
@RUN@
      $fwrite(f, " %0d %0d\n", tok_last, best_last);
      $fflush(f);
      if (pos < @PLEN@ - 1) cur = prompt[pos + 1];
      else begin
        cur = tok_last;
        if (tok_last == @STOP@) pos = @STEPS@;
      end
    end
    $fclose(f);
    $display("SIM DONE cycles=%0d", cyc);
    $finish;
  end
endmodule
"""


def write_system_tb(out, ims, prompt, steps, stop):
    P0 = ims[0].params
    D, XW, AB = P0["DIM"], P0["XW"], P0["AB"]
    tokw = max(1, (P0["VOCAB"] - 1).bit_length())
    posw = max(1, (P0["SEQ"] - 1).bit_length())
    dies, run = [], []
    n = len(ims)
    for k in range(n):
        prev = f"d{k - 1}" if k else None
        dies.append(f"""  reg start{k} = 0;
  wire done{k}, busy{k};
  wire [{tokw - 1}:0] tok{k};
  wire signed [47:0] best{k};
  wire [{D * XW - 1}:0] x{k};
  wire [{D * AB - 1}:0] a{k};
  d{k}_chip #(.MEMDIR("die_{k:02d}/")) d{k}(.clk(clk), .rst_n(rst_n), .start(start{k}), .tok_in(tok_in),
    .pos_in(pos_in), .done(done{k}), .tok_out(tok{k}), .best_logit(best{k}), .busy(busy{k}),
    .x_in({f'x{k - 1}' if k else "'0"}), .x_out(x{k}), .a_in({f'a{k - 1}' if k else "'0"}), .a_out(a{k}),
    .best_in({f'best{k - 1}' if k else "48'sd0"}), .besti_in({f'tok{k - 1}' if k else "'0"}));""")
        run.append(f"""      start{k} = 1; t0 = cyc; @(negedge clk); start{k} = 0;
      wait (done{k} == 1'b1); @(negedge clk);
      $fwrite(f, " %0d", cyc - t0);""")
    dies.append(f"  wire [{tokw - 1}:0] tok_last = tok{n - 1};\n  wire signed [47:0] best_last = best{n - 1};")
    tb = SYS_TB.replace("@DIES@", "\n".join(dies)).replace("@RUN@", "\n".join(run))
    for k_, v in dict(TOKW=tokw, POSW=posw, PLEN=len(prompt), STEPS=steps, STOP=stop).items():
        tb = tb.replace(f"@{k_}@", str(v))
    open(os.path.join(out, "tb_system.v"), "w").write(tb)
    with open(os.path.join(out, "prompt.hex"), "w") as fh:
        fh.writelines(f"{t:x}\n" for t in prompt)


def simulate_system(out, ims, prompt, steps, stop=1, timeout=6 * 3600):
    write_system_tb(out, ims, prompt, steps, stop)
    srcs = ["tb_system.v"] + [f"die_{k:02d}/engine.v" for k in range(len(ims))]
    t0 = time.time()
    cmd = ["verilator", "--binary", "-j", "2", "-O3", "--top-module", "tb", "-Wno-fatal", "-Wno-lint", "-Wno-style",
           "--x-initial", "fast", "--unroll-count", "65536", "--unroll-stmts", "1000000", *srcs, "-o", "simv"]
    r = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("verilator build failed:\n" + r.stderr[-4000:])
    r = subprocess.run(["./obj_dir/simv"], cwd=out, capture_output=True, text=True, timeout=timeout)
    if "SIM DONE" not in r.stdout:
        raise RuntimeError("simulation failed:\n" + (r.stdout + r.stderr)[-4000:])
    rows = []
    for line in open(os.path.join(out, "system_out.txt")):
        v = [int(x) for x in line.split()]
        if v:
            rows.append(dict(pos=v[0], cycles=v[1:-2], tok=v[-2], best=v[-1]))
    shutil.rmtree(os.path.join(out, "obj_dir"), ignore_errors=True)
    return rows, time.time() - t0


# ------------------------------------------------------------------ build + verify
def build_system(q: IntLlama, die_items: List[list], out: str, cfgs: List[dict]):
    """compile every die; returns the Images per die"""
    os.makedirs(out, exist_ok=True)
    ims = []
    for k, (items, cfg) in enumerate(zip(die_items, cfgs)):
        im = compile_llm(q, items=items, **cfg)
        d = os.path.join(out, f"die_{k:02d}")
        write_images(im, d)
        open(os.path.join(d, "engine.v"), "w").write(rename(gen_engine(im.params), f"d{k}"))
        ims.append(im)
    return ims


def golden_system(q: IntLlama, prompt, steps, stop=1):
    """integer-model run with the experts chosen per layer (for the cycle model)"""
    q.reset()
    rows, cur = [], prompt[0]
    for pos in range(steps):
        tr = {}
        lg = q.step(cur, pos, tr)
        a = int(np.argmax(lg))
        sels = {int(k[1:].split(".")[0]): list(v[-1]) for k, v in tr.items() if k.endswith(".sel")}
        rows.append(dict(pos=pos, tok=a, best=int(lg[a]), sels=sels, tin=cur))
        if pos < len(prompt) - 1:
            cur = prompt[pos + 1]
        else:
            cur = a
            if a == stop:
                break
    return rows


def verify(q, ims, out, prompt, steps, stop=1):
    gold = golden_system(q, prompt, steps, stop)
    chip, dt = simulate_system(out, ims, prompt, steps, stop)
    mism = sum(1 for g, c in zip(gold, chip) if (g["tok"], g["best"]) != (c["tok"], c["best"]))
    mism += abs(len(gold) - len(chip))
    cyc_ok = all(program_cycles(im, g["pos"], g["sels"], g["tin"]) == c["cycles"][k]
                 for g, c in zip(gold, chip) for k, im in enumerate(ims))
    return dict(tokens=len(chip), mismatches=mism, cycle_model_exact=cyc_ok, sim_seconds=dt,
                cycles_per_die=[float(np.mean([c["cycles"][k] for c in chip])) for k in range(len(ims))],
                generated=[c["tok"] for c in chip])


def emulate(q, ims, prompt, steps, stop=1, clock_mhz=1000.0, link_ns=0.0, log=print):
    """run the system without RTL: the integer model (bit-identical to the dies, as the RTL tests show)
    plus each die's instruction-level cycle model. This is how a system too big for RTL simulation
    (Kimi K2: 1T weights) is simulated."""
    rows = []
    t_all = time.time()
    q.reset()
    cur = prompt[0]
    for pos in range(steps):
        t0 = time.time()
        tr = {}
        lg = q.step(cur, pos, tr)
        a = int(np.argmax(lg))
        sels = {int(k[1:].split(".")[0]): list(v[-1]) for k, v in tr.items() if k.endswith(".sel")}
        cyc = [program_cycles(im, pos, sels, cur) for im in ims]
        ns = sum(cyc) * 1e3 / clock_mhz + link_ns * (len(ims) - 1)
        rows.append(dict(pos=pos, tok=a, best=int(lg[a]), cycles=cyc, ns=ns))
        log(f"  token {pos}: {a} ({sum(cyc):,} cycles over {len(ims)} dies = {ns / 1e3:.1f} us on chip; "
            f"{time.time() - t0:.1f} s to emulate)")
        if pos < len(prompt) - 1:
            cur = prompt[pos + 1]
        else:
            cur = a
            if a == stop:
                break
    return dict(tokens=len(rows), generated=[r["tok"] for r in rows],
                us_per_token=float(np.mean([r["ns"] for r in rows])) / 1e3,
                tokens_per_s=1e9 / float(np.mean([r["ns"] for r in rows])),
                cycles_per_die=[float(np.mean([r["cycles"][k] for r in rows])) for k in range(len(ims))],
                emulate_seconds=time.time() - t_all)


def describe(items):
    out = []
    for it in items:
        if it[0] == "embed":
            out.append("embedding" if len(it) == 1 else f"embedding rows {it[1]}-{it[2] - 1}")
        elif it[0] == "attn":
            out.append(f"L{it[1]} attention")
        elif it[0] == "ffn":
            out.append(f"L{it[1]} FFN" if it[3] is None else f"L{it[1]} experts {it[2]}-{it[3] - 1}")
        else:
            out.append(f"classifier rows {it[1]}-{it[2] - 1}")
    return ", ".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire system", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("tokenizer")
    ap.add_argument("-o", "--out", default="system_out")
    ap.add_argument("--dies", type=int, help="split into this many dies of about equal weight")
    ap.add_argument("--node", help="split as `hardwire plan` packs the model for this process node")
    ap.add_argument("--max-die-mm2", type=float, default=800.0)
    ap.add_argument("--wbits", type=int, default=8)
    ap.add_argument("--context", type=int)
    ap.add_argument("--banks", type=int, default=4)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--no-sim", action="store_true", help="generate the dies without simulating")
    ap.add_argument("--emulate", action="store_true",
                    help="no RTL: integer model + per-die cycle model (for systems too big for RTL simulation)")
    ap.add_argument("--clock-mhz", type=float, default=1000.0)
    ap.add_argument("--scales", help="activation scales file: reused if it exists, written after calibration")
    ap.add_argument("--cache-experts", type=int, default=0, help="quantized experts kept in memory per layer")
    ap.add_argument("--calib-steps", type=int, default=200)
    a = ap.parse_args(argv)
    W = load_model(a.model)
    if a.context:
        W.cfg.seq_len = min(a.context, W.cfg.seq_len)
    T = Tokenizer(a.tokenizer, W.cfg.vocab_size)
    sc = IntLlama.load_scales(a.scales) if a.scales and os.path.exists(a.scales) else None
    t0 = time.time()
    q = IntLlama(W, [[T.bos], T.encode("Tom and"), T.encode("The dog")], Params(WB=a.wbits), calib_steps=a.calib_steps,
                 scales=sc, cache_layers=4 if a.emulate else 0, cache_experts=a.cache_experts)
    if sc is None:
        print(f"calibrated in {time.time() - t0:.0f} s")
        if a.scales:
            q.save_scales(a.scales)
    if a.node:
        from . import multichip as M
        pl = M.plan(M.load_shape(a.model, W.cfg.seq_len), node=a.node, wbits=a.wbits, max_die_mm2=a.max_die_mm2)
        die_items = items_from_plan(pl, W.cfg, q.WCLS.shape[0])
    else:
        die_items = split_evenly(q, a.dies or 2)
    cfg = dict(nb=a.banks, ap=a.heads, rr=a.rows)
    if a.emulate:
        ims = [compile_llm(q, items=it, dry=True, **cfg) for it in die_items]
    else:
        ims = build_system(q, die_items, a.out, [cfg] * len(die_items))
    for k, items in enumerate(die_items):
        print(f"die {k}: {describe(items)}")
    rep = dict(model=os.path.basename(a.model), dies=[describe(i) for i in die_items])
    os.makedirs(a.out, exist_ok=True)
    if a.emulate:
        r = emulate(q, ims, [T.bos], a.steps, T.eos, a.clock_mhz)
        rep.update(r)
        print(f"{r['tokens']} tokens, {r['tokens_per_s']:,.0f} tokens/s at {a.clock_mhz:g} MHz (one user, links not "
              f"counted); text: {T.decode(r['generated'])!r}")
    elif not a.no_sim:
        r = verify(q, ims, a.out, [T.bos], a.steps, T.eos)
        rep.update(r)
        print(f"{r['tokens']} tokens {'bit-exact' if r['mismatches'] == 0 else str(r['mismatches']) + ' MISMATCHES'}, "
              f"cycle model {'exact' if r['cycle_model_exact'] else 'WRONG'}; text: {T.decode(r['generated'])!r}")
    json.dump(rep, open(os.path.join(a.out, "system.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
