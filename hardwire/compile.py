"""hardwire: compile neural-network weights into a manufacturable chip design.

    python -m hardwire MODEL [options]

MODEL is an .onnx file, or an .npz / PyTorch .pt state dict of an MLP.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

from . import physical, sim, tinytapeout, verilog
from .frontends import load_model
from .quantize import evaluate, quantize

UM2_PER_COST = 31.0          # calibrated on SG13G2: synthesized um^2 per adder-bit unit
TEMPLATE = os.path.join(os.path.dirname(__file__), "..", "templates", "ttihp-verilog-template")


def log(msg):
    print(f"[hardwire] {msg}", flush=True)


REQUANT_OPTS = [("shift", 12), ("mult", 4), ("mult", 12)]


def choose_quant(fm, calib, ex, ey, tol, prune, wbits, requant, train=None, ft_epochs=40):
    """Pick the cheapest (weight bits, requant mode) within `tol` of float accuracy.

    With training data each weight width is first quantization-aware fine-tuned.
    """
    from .finetune import finetune
    wb_opts = [int(wbits)] if wbits != "auto" else [2, 3, 4, 5, 6, 8]
    rq_opts = [o for o in REQUANT_OPTS if requant in ("auto", o[0])]
    if ex is None:
        wb = wb_opts[0] if wbits != "auto" else 4
        rq, mb = ("mult", 12) if requant == "auto" else rq_opts[-1]
        src = finetune(fm, *train, wb, epochs=ft_epochs) if train else fm
        return quantize(src, calib, wbits=wb, prune=prune, requant=rq, mbits=mb), []
    tried, best, most_acc = [], None, None
    ref = evaluate(fm, quantize(fm, calib, wbits=8), ex, ey).get("float_accuracy")
    for wb in wb_opts:
        src = finetune(fm, *train, wb, epochs=ft_epochs, verbose=False) if train else fm
        for rq, mb in rq_opts:
            qm = quantize(src, calib, wbits=wb, prune=prune, requant=rq, mbits=mb)
            e = evaluate(fm, qm, ex, ey)
            acc = e.get("int_accuracy", e["agreement_float_vs_int"])
            target = (ref if ref is not None else 1.0) - tol
            cost = verilog.estimate_parallel_cost(qm)
            tried.append(dict(wbits=wb, requant=rq, mbits=mb, finetuned=bool(train), accuracy=acc, cost=cost))
            log(f"  candidate w{wb} {rq}/{mb}: accuracy {acc:.3f} cost {cost}")
            if acc >= target and (best is None or cost < best[0]):
                best = (cost, qm)
            if most_acc is None or acc > most_acc[0]:
                most_acc = (acc, qm)
    if best is None:
        if wbits != "auto":
            # the user fixed the weight width: keep it, take the most accurate variant
            log(f"warning: no {wbits}-bit setting is within {tol:.1%} of float accuracy; "
                f"using the most accurate one ({most_acc[0]:.3f})")
            return most_acc[1], tried
        log("no setting reached the accuracy target; using 8-bit weights")
        return quantize(fm, calib, wbits=8, prune=prune, requant="mult"), tried
    return best[1], tried


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("-o", "--out", default="build")
    ap.add_argument("--name", default=None, help="design name (default: model file name)")
    ap.add_argument("--calib", help=".npy float inputs used to calibrate quantization")
    ap.add_argument("--eval-x", help=".npy float test inputs")
    ap.add_argument("--eval-y", help=".npy integer test labels")
    ap.add_argument("--train-x", help=".npy float training inputs (enables quantization-aware fine-tuning)")
    ap.add_argument("--train-y", help=".npy integer training labels")
    ap.add_argument("--finetune-epochs", type=int, default=40)
    ap.add_argument("--wbits", default="auto", help="weight bits (2=ternary..8) or 'auto'")
    ap.add_argument("--requant", default="auto", choices=["auto", "mult", "shift"])
    ap.add_argument("--tolerance", type=float, default=0.01, help="max accuracy drop for 'auto' (0.01=1%%)")
    ap.add_argument("--prune", type=float, default=0.0, help="fraction of smallest weights to zero")
    ap.add_argument("--arch", default="auto", choices=["auto", "parallel", "folded"])
    ap.add_argument("--area-budget", type=float, default=550_000,
                    help="um^2 of logic allowed for the parallel architecture in 'auto' (default ~ 8x4 TT tiles)")
    ap.add_argument("--clock-ns", type=float, default=20.0)
    ap.add_argument("--n-vectors", type=int, default=500, help="test vectors for bit-exact simulation")
    ap.add_argument("--layout", action="store_true", help="run synthesis + place & route + GDS")
    ap.add_argument("--baseline", action="store_true",
                    help="also synthesize a conventional programmable accelerator for comparison")
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--reuse-layout", action="store_true", help="skip place & route if a routed design exists")
    ap.add_argument("--author", default="")
    args = ap.parse_args(argv)

    t0 = time.time()
    name = args.name or os.path.splitext(os.path.basename(args.model))[0]
    name = "".join(c if c.isalnum() or c == "_" else "_" for c in name).lower()
    out = os.path.abspath(args.out)
    for sub in ("rtl", "verify"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    report = dict(model=os.path.abspath(args.model), name=name)

    # ---------------------------------------------------------------- 1. import
    fm = load_model(args.model)
    log(fm.summary())
    calib = np.load(args.calib) if args.calib else None
    ex = np.load(args.eval_x) if args.eval_x else None
    ey = np.load(args.eval_y) if args.eval_y else None
    if calib is None and ex is not None:
        calib = ex
    if calib is None:
        log("warning: no --calib data; assuming inputs in [-1, 1]")

    # ---------------------------------------------------------------- 2. quantize
    train = (np.load(args.train_x), np.load(args.train_y)) if args.train_x and args.train_y else None
    if calib is None and train is not None:
        calib = train[0]
    qm, tried = choose_quant(fm, calib, ex, ey, args.tolerance, args.prune, args.wbits, args.requant,
                             train, args.finetune_epochs)
    log(qm.summary())
    report["quantization"] = dict(wbits=qm.wbits, requant=qm.info["requant"], mbits=qm.mbits,
                                  input_scale=qm.input_scale, search=tried)
    if ex is not None:
        report["accuracy"] = evaluate(fm, qm, ex, ey)
        log(f"accuracy: {report['accuracy']}")
    qm.save(os.path.join(out, "qmodel.npz"))

    # ---------------------------------------------------------------- 3. architecture + RTL
    pcost = verilog.estimate_parallel_cost(qm) * UM2_PER_COST
    arch = args.arch if args.arch != "auto" else ("parallel" if pcost <= args.area_budget else "folded")
    log(f"architecture: {arch} (parallel estimate {pcost / 1e3:.0f}k um^2, budget {args.area_budget / 1e3:.0f}k)")
    if arch == "parallel":
        core_v, meta = verilog.gen_parallel(qm)
    else:
        core_v, meta = verilog.gen_folded(qm)
    top = f"tt_um_hardwire_{name}"[:60]
    wrap_v = tinytapeout.gen_wrapper(qm, top)
    open(os.path.join(out, "rtl", "hw_core.v"), "w").write(core_v)
    open(os.path.join(out, "rtl", "project.v"), "w").write(wrap_v)
    report["architecture"] = {k: v for k, v in meta.items() if k != "prog_tables"}

    # ---------------------------------------------------------------- 4. bit-exact verification
    vd = os.path.join(out, "verify")
    rng = np.random.default_rng(1)
    if ex is not None:
        xs = qm.quantize_input(ex[: args.n_vectors])
    else:
        xs = qm.quantize_input(calib[: args.n_vectors]) if calib is not None else \
            rng.integers(-128, 128, size=(args.n_vectors, qm.n_in))
    # add random int8 corner cases so every adder sees extreme values
    corner = np.concatenate([np.full((1, qm.n_in), 127), np.full((1, qm.n_in), -128),
                             rng.integers(-128, 128, size=(20, qm.n_in))])
    xs = np.concatenate([xs, corner]).astype(np.int64)
    n = sim.write_vectors(qm, xs, vd, meta)
    shutil.copy(os.path.join(out, "rtl", "hw_core.v"), vd)
    shutil.copy(os.path.join(out, "rtl", "project.v"), vd)
    open(os.path.join(vd, "tb_core.v"), "w").write(sim.gen_core_tb(qm, meta, n, stream=(arch == "parallel")))
    open(os.path.join(vd, "tb_tt.v"), "w").write(sim.gen_tt_tb(qm, top, n, meta["latency"]))
    if not args.no_sim:
        r1 = sim.run_iverilog(vd, ["hw_core.v", "tb_core.v"], "tb")
        r2 = sim.run_iverilog(vd, ["hw_core.v", "project.v", "tb_tt.v"], "tb_tt")
        report["verification"] = dict(core={k: v for k, v in r1.items() if k != "log"},
                                      pins={k: v for k, v in r2.items() if k != "log"})
        log(f"verification core: {report['verification']['core']}")
        log(f"verification pins: {report['verification']['pins']}")
        if not (r1.get("ok") and r2.get("ok")):
            log("VERIFICATION FAILED - stopping")
            json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=2)
            return 1

    # ---------------------------------------------------------------- 5. physical design
    tiles = "?"
    if args.layout:
        ld = os.path.join(out, "layout")
        log("synthesis (yosys, IHP SG13G2)...")
        syn = physical.synthesize([os.path.join(out, "rtl", "hw_core.v"), os.path.join(out, "rtl", "project.v")],
                                  top, os.path.join(ld, "synth"), args.clock_ns)
        report["synthesis"] = {k: v for k, v in syn.items() if k not in ("stat",)}
        log(f"synthesized cell area: {syn['area_um2']:.0f} um^2")
        tiles = tinytapeout.pick_tiles(syn["area_um2"]) or "too big for Tiny Tapeout"
        log(f"Tiny Tapeout size: {tiles}")
        log("place & route (OpenROAD)... this can take a while")
        util = 40.0
        pdir_ = os.path.join(ld, "pnr")
        import hashlib
        nl_hash = hashlib.sha256(open(syn["netlist"], "rb").read()).hexdigest()
        prev = os.path.join(pdir_, "pnr.json")
        prev = json.load(open(prev)) if os.path.exists(prev) else {}
        if args.reuse_layout and prev.get("netlist_sha256") == nl_hash:
            pnr = prev
            log("reusing existing routed design (identical netlist)")
        else:
            pnr = physical.place_and_route(syn["netlist"], top, pdir_, args.clock_ns, utilization=util)
            pnr["netlist_sha256"] = nl_hash
            json.dump(pnr, open(os.path.join(pdir_, "pnr.json"), "w"), indent=2)
        gds = physical.write_gds(pnr["def"], top, os.path.join(ld, f"{top}.gds"))
        pnr["gds"] = gds
        png = physical.render_png(gds, os.path.join(ld, f"{top}.png"))
        if png:
            pnr["png"] = png
        report["layout"] = pnr
        log("gate-level simulation of the routed netlist + measured power...")
        n_pw = min(n, 100)
        tbp = os.path.join(ld, "power", "tb_tt_power.v")
        os.makedirs(os.path.dirname(tbp), exist_ok=True)
        open(tbp, "w").write(sim.gen_tt_tb(qm, top, n_pw, meta["latency"]))
        for f in ("vec_x.hex", "vec_class.hex"):
            shutil.copy(os.path.join(vd, f), os.path.join(ld, "power", f))
        pw = physical.gate_level_power(pnr["odb"], pnr["netlist"], tbp, "tb_tt", os.path.join(ld, "power"),
                                       n_pw, args.clock_ns)
        report["gate_level"] = pw
        log(f"gate-level: {pw}")
        if pw.get("gls_mismatches") != 0:
            log("GATE-LEVEL MISMATCH - the routed netlist does not match the model")
        log(f"layout: {json.dumps({k: v for k, v in pnr.items() if k != 'def'})}")
        if args.baseline:
            report["baseline"] = _baseline(qm, out, args.clock_ns)
    else:
        tiles = tinytapeout.pick_tiles(pcost if arch == "parallel" else verilog.estimate_folded_cost(qm) * UM2_PER_COST) \
            or "8x4"

    # ---------------------------------------------------------------- 6. Tiny Tapeout project
    proj = tinytapeout.write_project(
        out, TEMPLATE if os.path.isdir(TEMPLATE) else None, top, core_v, wrap_v,
        sim.gen_tt_tb(qm, top, n, meta["latency"]), vd, qm,
        tiles if tiles in tinytapeout.TILE_OPTIONS else "8x4", int(1e9 / args.clock_ns),
        f"hardwire: {name}", args.author)
    report["tinytapeout_project"] = proj
    report["tiles"] = tiles
    report["seconds"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=2, default=str)
    open(os.path.join(out, "REPORT.md"), "w").write(_markdown(report, qm))
    log(f"done in {report['seconds']} s -> {out}")
    return 0


def _baseline(qm, out, clock_ns):
    """Conventional programmable accelerator with the same datapath, for comparison."""
    bd = os.path.join(out, "baseline")
    os.makedirs(bd, exist_ok=True)
    v, meta = verilog.gen_folded(qm, name="hw_core", programmable=True)
    open(os.path.join(bd, "hw_core_programmable.v"), "w").write(v)
    syn = physical.synthesize([os.path.join(bd, "hw_core_programmable.v")], "hw_core",
                              os.path.join(bd, "synth"), clock_ns)
    v2, meta2 = verilog.gen_folded(qm, name="hw_core")
    open(os.path.join(bd, "hw_core_folded_rom.v"), "w").write(v2)
    syn2 = physical.synthesize([os.path.join(bd, "hw_core_folded_rom.v")], "hw_core",
                               os.path.join(bd, "synth_rom"), clock_ns)
    return dict(programmable_area_um2=syn["area_um2"], programmable_latency_cycles=meta["latency"],
                hardwired_rom_area_um2=syn2["area_um2"], hardwired_rom_latency_cycles=meta2["latency"])


def _markdown(r, qm):
    L = [f"# hardwire report: {r['name']}", "", "```", qm.summary(), "```", ""]
    if "accuracy" in r:
        a = r["accuracy"]
        L += [f"* float accuracy: {a.get('float_accuracy', 0):.3%}",
              f"* chip (integer) accuracy: {a.get('int_accuracy', 0):.3%}", ""]
    A = r["architecture"]
    L += [f"* architecture: **{A['arch']}**, latency {A['latency']} cycles"]
    if "verification" in r:
        v = r["verification"]
        L += [f"* bit-exact simulation: core {v['core'].get('vectors')} vectors, "
              f"{v['core'].get('mismatches')} mismatches; pin-level {v['pins'].get('mismatches')} mismatches"]
    if "synthesis" in r:
        L += [f"* synthesized logic area: {r['synthesis']['area_um2']:.0f} um^2 (IHP SG13G2 130 nm)"]
    if "layout" in r:
        y = r["layout"]
        L += [f"* die: {y.get('die_um')} um, utilization {y.get('utilization_pct')}%",
              f"* timing: setup slack {y.get('setup_slack_ns')} ns, hold slack {y.get('hold_slack_ns')} ns",
              f"* routing DRC violations: {y.get('drc_violations')}", f"* GDS: `{y.get('gds')}`"]
    if "gate_level" in r:
        g = r["gate_level"]
        L += [f"* routed gate netlist re-simulated: {g.get('gls_vectors')} vectors, "
              f"{g.get('gls_mismatches')} mismatches",
              f"* measured average power (through the pin protocol): {g.get('power_w', 0) * 1e3:.3f} mW",
              f"* energy per inference incl. loading inputs over 8 pins: {g.get('energy_per_inference_nj', 0):.3f} nJ"]
    if "baseline" in r:
        b = r["baseline"]
        L += ["", "## Hardwired vs programmable", "",
              f"* programmable accelerator (weights in registers): {b['programmable_area_um2']:.0f} um^2, "
              f"{b['programmable_latency_cycles']} cycles",
              f"* hardwired ROM version: {b['hardwired_rom_area_um2']:.0f} um^2, "
              f"{b['hardwired_rom_latency_cycles']} cycles"]
    L += ["", f"* Tiny Tapeout size: {r.get('tiles')}", f"* project folder: `{r['tinytapeout_project']}`", ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
