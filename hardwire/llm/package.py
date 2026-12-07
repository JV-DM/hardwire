"""`hardwire chip`: compile a model into a complete chip package in one command.

    hardwire chip stories260K.bin tok512.bin -o chip_stories260k

Steps, each recorded in the package's reports/:

  1. plan      choose the engine size (or take --banks/--heads/...); refuse models that
               need more than one die (use `hardwire plan` for those)
  2. compile   weights -> program + ROM images -> Verilog (rtl/)
  3. verify    simulate the chip RTL, with the generated mask-ROM banks, against the
               bit-exact integer model; every token and logit must match
  4. ROMs      harden every ROM segment: GDS, LEF, Liberty, LVS netlist, Verilog model (rom/)
  5. signoff   IHP DRC on every ROM macro and LVS on a sample (if KLayout >= 0.30.5 is set up)
  6. synth     optional: synthesize the engine core with Yosys for its real cell area
  7. package   README, MANIFEST (sha256 of every file) and TAPEOUT_CHECKLIST with what is
               done and what is still open before a foundry submission
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

from . import planner as P
from .intmodel import Params
from .run_chip import build, golden_run, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SIGNOFF = os.path.join(ROOT, "tools", "rom_signoff.sh")


def _log(msg):
    print(f"[hardwire chip] {msg}", flush=True)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _choose_config(cfg, wbits, target_tps, max_area_mm2, clock_mhz, objective="efficient", shape=None):
    rows = _sweep_moe(shape, wbits, clock_mhz) if shape is not None else P.sweep(cfg, clock_mhz, wbits)
    if target_tps:
        ok = [r for r in rows if r["tokens_per_s"] >= target_tps]
        if not ok:
            raise SystemExit(f"no configuration reaches {target_tps} tokens/s on one die")
        return min(ok, key=lambda r: r["area_mm2"])
    if max_area_mm2:
        ok = [r for r in rows if r["area_mm2"] <= max_area_mm2]
        if not ok:
            raise SystemExit(f"nothing fits in {max_area_mm2} mm2 (smallest: {min(r['area_mm2'] for r in rows):.1f})")
        return max(ok, key=lambda r: r["tokens_per_s"])
    if objective == "smallest":
        return min(rows, key=lambda r: (r["area_mm2"], -r["tokens_per_s"]))
    if objective == "fastest":
        return max(rows, key=lambda r: (r["tokens_per_s"], -r["area_mm2"]))
    return max(rows, key=lambda r: r["tokens_per_s"] / r["area_mm2"])     # most tokens/s per mm2


def _sweep_moe(shape, wbits, clock_mhz):
    """engine sizes for a mixture-of-experts / latent-attention / untied model, with the planner's exact per-die cycle model"""
    from . import multichip as M
    ops = [o for b in M.blocks(shape) for o in b.ops]
    lane = 2 if wbits <= 2 else 4 if wbits <= 4 else 8
    rom_bits = sum(b.weights * (8 if b.head else lane) for b in M.blocks(shape))
    kv_bits = sum(b.kv_values for b in M.blocks(shape)) * shape.seq_len * 12
    mem = rom_bits * P.AREA["rom_um2_per_bit"] + kv_bits * P.AREA["sram_um2_per_bit"]
    hw = (shape.kv_lora + shape.rope_dim if shape.mla else shape.hd) // 8     # words per attention head
    pts = range(0, shape.seq_len, max(1, shape.seq_len // 64))
    rows = []
    for nb in [2 ** k for k in range(0, 12)]:
        for ap in [a for a in range(1, shape.n_heads + 1) if shape.n_heads % a == 0]:
            for wpc in [w for w in range(1, hw + 1) if hw % w == 0]:
                for ppc in [x for x in (1, 2, 4, 8, 16, 32) if shape.seq_len % x == 0]:
                    for rr in (1, 2, 4, 8):
                        cfg = dict(banks=nb, rows=rr, heads=ap, wpc=wpc, ppc=ppc)
                        cyc = sum(M.die_cycles(ops, cfg, p_) for p_ in pts) / len(pts)
                        logic = M.die_logic_um2_130(nb, rr, ap, wpc, ppc, wbits)
                        rows.append(dict(banks=nb, heads=ap, wpc=wpc, ppc=ppc, rows=rr, cycles=round(cyc),
                                         tokens_per_s=clock_mhz * 1e6 / cyc, area_mm2=(logic + mem) / 1e6,
                                         logic_mm2=logic / 1e6, rom_mm2=rom_bits * P.AREA["rom_um2_per_bit"] / 1e6,
                                         kv_mm2=kv_bits * P.AREA["sram_um2_per_bit"] / 1e6))
    return rows


def _signoff_available():
    """IHP_PDK set, and KLayout >= 0.30.5 either on PATH or as a Qt-free build in KLAYOUT_DIR."""
    pdk = os.environ.get("IHP_PDK", "")
    if not os.path.isdir(os.path.join(pdk, "libs.tech", "klayout")):
        return False
    k = os.environ.get("KLAYOUT_DIR")
    if k:
        return os.path.exists(os.path.join(k, "strmrun")) and bool(os.environ.get("KLAYOUT_SRC"))
    if not shutil.which("klayout"):
        return False
    v = subprocess.run(["klayout", "-v"], capture_output=True, text=True).stdout.split()
    try:
        return tuple(int(x) for x in v[-1].split(".")[:3]) >= (0, 30, 5)
    except (ValueError, IndexError):
        return False


def _drc(gds, top, rep):
    r = subprocess.run([SIGNOFF, "drc", gds, top, rep], capture_output=True, text=True, timeout=3600)
    import klayout.rdb as rdb
    db = rdb.ReportDatabase("")
    db.load(rep)
    return {c.name(): c.num_items() for c in db.each_category() if c.num_items() > 0}


def _lvs(gds, top, cir, rep):
    r = subprocess.run([SIGNOFF, "lvs", gds, top, cir, rep], capture_output=True, text=True, timeout=7200)
    return "Netlists match" in r.stdout


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire chip", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="llama2.c model .bin, or a hardwire .npz (dense or mixture of experts)")
    ap.add_argument("tokenizer", help="llama2.c tokenizer .bin")
    ap.add_argument("-o", "--out", default="chip_out", help="package folder")
    ap.add_argument("--wbits", type=int, default=8, help="weight bits: 8, 4 or 2 (ternary)")
    ap.add_argument("--context", type=int, default=None, help="KV-cache length in tokens (default: the model's)")
    g = ap.add_argument_group("engine size (default: chosen automatically)")
    g.add_argument("--banks", type=int)
    g.add_argument("--heads", type=int)
    g.add_argument("--wpc", type=int, default=1)
    g.add_argument("--ppc", type=int, default=1)
    g.add_argument("--rows", type=int, default=1)
    g.add_argument("--target-tps", type=float, help="smallest chip that reaches this many tokens/s")
    g.add_argument("--max-area", type=float, help="fastest chip within this many mm2")
    g.add_argument("--objective", default="efficient", choices=["efficient", "smallest", "fastest"],
                   help="automatic size: most tokens/s per mm2 (default), smallest area, or highest speed")
    ap.add_argument("--clock-mhz", type=float, default=50.0)
    ap.add_argument("--steps", type=int, default=32, help="tokens to verify in RTL simulation")
    ap.add_argument("--prompt", default="", help="prompt for the verification run")
    ap.add_argument("--no-gds", action="store_true", help="skip ROM layout generation")
    ap.add_argument("--no-signoff", action="store_true", help="skip DRC/LVS of the ROM macros")
    ap.add_argument("--synth", action="store_true", help="also synthesize the engine core (slow for big engines)")
    ap.add_argument("--lvs-max-cells", type=int, default=20000, help="largest macro LVS-checked automatically")
    ap.add_argument("--lvs-all", action="store_true", help="LVS every ROM macro (slow: >30 min per 64k-cell macro)")
    a = ap.parse_args(argv)

    t0 = time.time()
    out = os.path.abspath(a.out)
    for sub in ("rtl", "rom", "reports"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    rep = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "model": os.path.basename(a.model)}

    # 1. plan
    from .model import load_model
    from . import multichip as M
    Wm = load_model(a.model)
    cfg = Wm.cfg
    if a.context:
        cfg.seq_len = min(a.context, cfg.seq_len)
    # the planner's per-op model covers experts, latent attention and a separate classifier table
    exact_ops = cfg.moe or cfg.mla or any(cfg.layer_windows) or not np.array_equal(Wm.wcls, Wm.tok_emb)
    shape = M.load_shape(a.model, cfg.seq_len) if exact_ops else None
    del Wm
    if a.banks is None or a.heads is None:
        r = _choose_config(cfg, a.wbits, a.target_tps, a.max_area, a.clock_mhz, a.objective, shape)
        nb, hp, wpc, ppc, rr = r["banks"], r["heads"], r["wpc"], r["ppc"], r["rows"]
        _log(f"plan: {nb} banks x {8 * rr} lanes, {hp} heads, {wpc} word(s) and {ppc} position(s) per head per cycle "
             f"-> {r['tokens_per_s']:,.0f} tokens/s, {r['area_mm2']:.1f} mm2 (planner estimate)")
    else:
        nb, hp, wpc, ppc, rr = a.banks, a.heads, a.wpc, a.ppc, a.rows
    if shape is None:
        est = P.area_um2(cfg, nb, hp, a.wbits, wpc=wpc, ppc=ppc, rr=rr)
        cyc = P.mean_cycles(cfg, nb, hp, None, wpc, ppc, rr)
        cycles_at = lambda pos: P.cycles_per_token(cfg, nb, hp, pos, wpc=wpc, ppc=ppc, rr=rr)
    else:
        row = next(r_ for r_ in _sweep_moe(shape, a.wbits, a.clock_mhz) if (r_["banks"], r_["heads"], r_["wpc"],
                   r_["ppc"], r_["rows"]) == (nb, hp, wpc, ppc, rr))
        est = dict(logic=row["logic_mm2"] * 1e6, rom=row["rom_mm2"] * 1e6, kv_sram=row["kv_mm2"] * 1e6,
                   total=row["area_mm2"] * 1e6)
        cyc = row["cycles"]
        ops = [o for b in M.blocks(shape) for o in b.ops]
        cfgd = dict(banks=nb, rows=rr, heads=hp, wpc=wpc, ppc=ppc)
        cycles_at = lambda pos: M.die_cycles(ops, cfgd, pos)
    rep["plan"] = dict(banks=nb, heads=hp, wpc=wpc, ppc=ppc, rows=rr, wbits=a.wbits, context=cfg.seq_len,
                       experts=cfg.n_experts, top_k=cfg.top_k, shared_experts=cfg.n_shared,
                       latent_attention=dict(q_lora=cfg.q_lora, kv_lora=cfg.kv_lora, rope_dim=cfg.rope_dim)
                       if cfg.mla else None,
                       clock_mhz=a.clock_mhz, mean_cycles_per_token=cyc, tokens_per_s=a.clock_mhz * 1e6 / cyc,
                       area_mm2={k: v / 1e6 for k, v in est.items()})
    if est["total"] / 1e6 > 800:
        raise SystemExit(f"this model needs {est['total'] / 1e6:,.0f} mm2: more than one die. "
                         f"Run `hardwire plan {a.model} --node ihp130` for a multi-chip plan.")

    # 2. compile
    _log("compile: weights -> program, ROM images, Verilog")
    W, T, q, im = build(a.model, a.tokenizer, os.path.join(out, "rtl"), Params(WB=a.wbits), nb=nb, ap=hp, wpc=wpc,
                        ppc=ppc, rr=rr, context=cfg.seq_len)
    rep["compile"] = dict(instructions=len(im.prog), weight_rom_bits=im.stats["weight_rom_bits"],
                          parameters=W.n_params())

    # 3. verify (with the generated mask-ROM banks)
    prompt = T.encode(a.prompt) if a.prompt else [T.bos]
    _log(f"verify: simulating {a.steps} tokens on the RTL with the mask-ROM banks")
    gold = golden_run(q, prompt, a.steps, stop=T.eos)
    chip, dt = simulate(os.path.join(out, "rtl"), im, prompt, a.steps, mask_rom=True, stop=T.eos)
    mism = sum(1 for g_, c in zip(gold, chip) if g_ != c[:3]) + abs(len(gold) - len(chip))
    cycles = [c[3] for c in chip]
    pred = [cycles_at(c[0]) for c in chip]
    gen = [c[1] for c in chip]
    text = T.decode(prompt[1:] + gen[len(prompt) - 1:]) if len(prompt) > 1 else T.decode(gen)
    rep["verify"] = dict(tokens=len(chip), mismatches=mism, bit_exact=mism == 0,
                         cycle_model_exact=cycles == pred, mean_cycles=float(np.mean(cycles)),
                         text=text, sim_seconds=round(dt, 1))
    _log(f"verify: {len(chip)} tokens, {'bit-exact' if mism == 0 else f'{mism} MISMATCHES'}; text: {text[:60]!r}")
    if mism:
        json.dump(rep, open(os.path.join(out, "reports", "build.json"), "w"), indent=1, default=str)
        raise SystemExit("verification failed: the package is not usable (see reports/build.json)")

    # 4. ROM macros
    from ..rom.emit import emit
    from ..rom import views, bank as B
    from ..rom.layout import RomLayout
    romdir = os.path.join(out, "rom")
    if not a.no_gds:
        _log("ROMs: generating layout for every segment")
        e = emit(im, romdir, gds=False)          # Verilog of every bank (wrapper + array models)
        char = json.load(open(os.path.join(ROOT, "results", "rom_read_characterization.json")))
        segs, area = [], 0.0
        for name, words, width in (("llm_wrom", im.wrom or [0], im.params["R"] * 8 * im.params["WBL"]),
                                   ("llm_crom", im.crom, im.params["R"] * 64), ("llm_rqrom", im.rq, 24)):
            for b in range(im.params["NB"]):
                img = [(w >> (b * width)) & ((1 << width) - 1) for w in words]
                p = B.plan(len(img), width)
                for s_, bits in enumerate(B.segment_bits(img, p)):
                    mn = f"{name}_b{b}_seg{s_}"
                    L = RomLayout(bits, mn).build()
                    L.write(os.path.join(romdir, mn + ".gds"))
                    area += L.area_um2()
                    segs.append(mn)
                    open(os.path.join(romdir, mn + ".lef"), "w").write(views.lef(L))
                    open(os.path.join(romdir, mn + ".lib"), "w").write(views.liberty(L, char, "tt"))
                    open(os.path.join(romdir, mn + "_ss.lib"), "w").write(views.liberty(L, char, "ss"))
                    open(os.path.join(romdir, mn + ".cir"), "w").write(views.lvs_netlist(L))
        e["macro_area_um2"] = area
        rep["rom"] = dict(segments=len(segs), macro_area_mm2=e["macro_area_um2"] / 1e6, banks=e["info"])
        _log(f"ROMs: {len(segs)} segments, {e['macro_area_um2'] / 1e6:.2f} mm2 of macros")

        # 5. signoff
        if not a.no_signoff and _signoff_available():
            _log("signoff: IHP DRC on every ROM macro, LVS on the smallest of each kind")
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=max(1, min(4, os.cpu_count() or 1))) as ex:
                res = ex.map(lambda nm: (nm, _drc(os.path.join(romdir, nm + ".gds"), nm,
                                                  os.path.join(out, "reports", nm + ".lyrdb"))), segs)
                drc = dict(res)
            # LVS time grows faster than linearly with cell count: check the smallest macro of each
            # kind, up to --lvs-max-cells (the generator is the same for every macro)
            cells = {nm: sum(1 for _ in open(os.path.join(romdir, nm + ".cir"))) for nm in segs}
            lvs, lvs_skipped = {}, []
            for kind in ("llm_wrom", "llm_crom", "llm_rqrom"):
                cand = sorted((x for x in segs if x.startswith(kind)), key=lambda x: cells[x])
                todo = cand if a.lvs_all else cand[:1]
                for nm in todo:
                    if cells[nm] > a.lvs_max_cells and not a.lvs_all:
                        lvs_skipped.append(nm)
                        continue
                    lvs[nm] = _lvs(os.path.join(romdir, nm + ".gds"), nm, os.path.join(romdir, nm + ".cir"),
                                   os.path.join(out, "reports", nm + ".lvsdb"))
            bad = {k: v for k, v in drc.items() if v}
            rep["signoff"] = dict(drc_macros=len(drc), drc_clean=not bad, drc_violations=bad, lvs=lvs,
                                  lvs_clean=bool(lvs) and all(lvs.values()), lvs_skipped_too_large=lvs_skipped)
            _log(f"signoff: DRC {'clean' if not bad else 'VIOLATIONS'} on {len(drc)} macros; "
                 f"LVS {'match' if all(lvs.values()) else 'MISMATCH'} on {len(lvs)}")
        else:
            rep["signoff"] = dict(skipped=True, reason="--no-signoff" if a.no_signoff else
                                  "IHP_PDK or KLayout >= 0.30.5 not found (see docs/getting-started.md)")

    # 6. synthesis of the core (optional)
    if a.synth:
        from .. import physical
        _log("synth: Yosys on the engine core (memories excluded)")
        s = physical.synthesize([os.path.join(out, "rtl", "llm_engine.v")], "llm_engine",
                                os.path.join(out, "synth"), 1000 / a.clock_mhz, area_only=True)
        rep["synth"] = dict(core_cell_area_mm2=s["area_um2"] / 1e6)

    # 7. package files
    open(os.path.join(out, "rtl", "rerun_verification.sh"), "w").write(
        "#!/bin/bash\n# Simulate the chip RTL with the mask-ROM banks; output: chip_out.txt (pos token logit cycles)\n"
        "set -e\ncd \"$(dirname \"$0\")\"\n"
        "verilator --binary -j 1 --output-split 4000 -CFLAGS -O1 --top-module tb -Wno-fatal -Wno-lint -Wno-style --x-initial fast "
        "--unroll-count 65536 --unroll-stmts 1000000 -DMASK_ROM tb_llm.v llm_engine.v rom/*.v -o simv\n"
        "./obj_dir/simv\n")
    os.chmod(os.path.join(out, "rtl", "rerun_verification.sh"), 0o755)
    rep["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    rep["build_seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(out, "reports", "build.json"), "w"), indent=1, default=str)
    open(os.path.join(out, "TAPEOUT_CHECKLIST.md"), "w").write(checklist(rep))
    open(os.path.join(out, "README.md"), "w").write(package_readme(rep, a))
    manifest = {}
    for f in sorted(glob.glob(os.path.join(out, "**", "*"), recursive=True)):
        if os.path.isfile(f) and "/obj_dir/" not in f and not f.endswith((".vvp",)) and os.path.basename(f) != "simv":
            manifest[os.path.relpath(f, out)] = dict(bytes=os.path.getsize(f), sha256=_sha(f))
    json.dump(manifest, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    shutil.rmtree(os.path.join(out, "rtl", "obj_dir"), ignore_errors=True)
    _log(f"done in {rep['build_seconds']} s -> {out} (open README.md there)")
    return 0


def checklist(rep):
    v, so = rep.get("verify", {}), rep.get("signoff", {})
    rows = [
        ("Model compiled to RTL (engine + program + ROM images)", "done", "rtl/llm_engine.v"),
        ("RTL bit-exact against the integer model (every token and logit)",
         "done" if v.get("bit_exact") else "FAILED", f"{v.get('tokens')} tokens, reports/build.json"),
        ("Cycle model matches simulation exactly", "done" if v.get("cycle_model_exact") else "check", ""),
        ("Weight / classifier / requant ROMs as mask-ROM macros (GDS, LEF, Liberty, LVS netlist)",
         "done" if "rom" in rep else "skipped", "rom/"),
        ("ROM macros DRC-clean (IHP deck)", "done" if so.get("drc_clean") else ("skipped" if so.get("skipped") else "FAILED"),
         f"{so.get('drc_macros', 0)} macros"),
        ("ROM macros LVS-clean (IHP deck, sample)", "done" if so.get("lvs_clean") else ("skipped" if so.get("skipped") else "FAILED"),
         (", ".join(so.get("lvs", {})) + (f"; larger macros not run: {len(so['lvs_skipped_too_large'])} "
          "(use --lvs-all)" if so.get("lvs_skipped_too_large") else "")) if so.get("lvs") else ""),
        ("Read timing of the ROM characterized (IHP PSP models, corners)", "done",
         "results/rom_read_characterization.json in the hardwire repo"),
        ("KV cache, score buffer, host port, link and pad ring (chip_top)", "open",
         "run `hardwire layout` (docs/layout.md): SRAM macros, SPI port, link, IHP I/O cells"),
        ("Full-chip floorplan, place and route with the macros (OpenROAD)", "open", "`hardwire layout`"),
        ("Full-chip DRC (incl. metal fill and seal ring) and LVS", "open", "`hardwire layout --lvs`"),
        ("Static timing at the slow corner (OpenSTA) on the routed chip", "open",
         "reports/timing_* of `hardwire layout`; the engine needs pipelining to close 25 MHz"),
        ("Package and board", "open", "`hardwire board` (docs/board.md)"),
        ("Foundry submission (IHP open MPW or Europractice)", "open", "docs/tapeout.md"),
    ]
    out = ["# Tape-out checklist", "",
           "This package is verified up to the hardened ROM macros. `hardwire layout` takes it the rest of",
           "the way to a GDSII (pads, macros, place and route, DRC/LVS); `docs/tapeout.md` explains each step.", "",
           "| step | status | where |", "|---|---|---|"]
    for a_, b_, c_ in rows:
        mark = {"done": "✅ done", "open": "⬜ open", "skipped": "⚪ skipped"}.get(b_, f"❌ {b_}")
        out.append(f"| {a_} | {mark} | {c_} |")
    return "\n".join(out) + "\n"


def package_readme(rep, a):
    p, v = rep["plan"], rep["verify"]
    ar = p["area_mm2"]
    rom = rep.get("rom", {})
    return f"""# Chip package: {rep['model']}

Built by `hardwire chip` on {rep['finished']} in {rep['build_seconds']} s.

## What this chip is

A chip that runs **{rep['model']}** and nothing else: its {rep['compile']['parameters']:,} weights are
built into mask-programmed ROM, and a fixed engine (no software, no instruction memory beyond the
{rep['compile']['instructions']}-instruction program) generates one token at a time.

| | |
|---|---|
| Engine | {p['banks']} weight banks × {8 * p['rows']} lanes, {p['heads']} attention heads in parallel ({p['wpc']} word{'s' if p['wpc'] > 1 else ''} and {p['ppc']} position{'s' if p['ppc'] > 1 else ''} per head per cycle) |
| Weights | {p['wbits']}-bit{f" · mixture of experts: {p['experts']} experts, {p['top_k']} per token" + (f", {p['shared_experts']} shared" if p['shared_experts'] else "") if p.get('experts') else ""} |
| Context | {p['context']} tokens |
| Speed | {p['tokens_per_s']:,.0f} tokens/s at {p['clock_mhz']:.0f} MHz ({p['mean_cycles_per_token']:,.0f} cycles per token, from the exact cycle model) |
| Estimated area | {ar['total']:.1f} mm² (logic {ar['logic']:.1f}, weight ROM {ar['rom']:.1f}, KV cache {ar['kv_sram']:.1f}) in IHP SG13G2 130 nm |
| ROM macros generated | {rom.get('segments', 0)} segments, {rom.get('macro_area_mm2', 0):.2f} mm² |

## Verified

- The RTL generated {v['tokens']} tokens **bit-exact** against the integer reference model, running on
  the generated mask-ROM banks (switch-level array models + their real periphery RTL).
- Text produced by the simulated chip: “{v['text'][:200]}”
- See `reports/build.json` for every number and `TAPEOUT_CHECKLIST.md` for what is still open
  before a foundry submission.

## Folders

| folder | contents |
|---|---|
| `rtl/` | `llm_engine.v` (top module `llm_chip`), ROM/program images (`*.hex`), testbench |
| `rtl/rom/` | Verilog of every ROM bank: switch-level array models + decode/precharge/sampling periphery |
| `rom/` | per ROM segment: `.gds` layout, `.lef` abstract, `.lib` timing (tt / ss), `.cir` LVS netlist |
| `reports/` | `build.json` (plan, verification, signoff), DRC (`.lyrdb`) and LVS (`.lvsdb`) reports |
| `MANIFEST.json` | sha256 of every file in the package |

## Re-run the verification

```bash
cd rtl && ./rerun_verification.sh      # rebuilds the simulator and writes chip_out.txt
```
"""


if __name__ == "__main__":
    raise SystemExit(main())
