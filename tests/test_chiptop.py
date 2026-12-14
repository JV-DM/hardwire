"""The die as the board sees it: chip_top (pad ring, SPI host port, chip-to-chip link, KV cache and
score buffer on SRAM macros clocked on the falling edge, mask-ROM tables, slow or fast link, optional PLL) driven by the same SPI
transactions as the board firmware. Tokens and logits must equal the integer model, and the CYCLES
register must equal the cycle model, for one die and for a 3-die daisy chain.

usage: python tests/test_chiptop.py tok512.bin
       (SRAM macros need HARDWIRE_ORFS_PLATFORM = OpenROAD-flow-scripts flow/platforms/ihp-sg13g2;
        without it the memories stay flip-flops)
"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_llm_chip import random_model
from hardwire.llm.run_chip import build, golden_run
from hardwire.llm.planner import cycles_per_token
from hardwire.llm.compiler import compile_llm, write_images
from hardwire.llm import system as S, chiptop as C

PLAT = os.environ.get("HARDWIRE_ORFS_PLATFORM")


def main(tok):
    with tempfile.TemporaryDirectory() as out:
        rm = os.path.join(out, "rand.bin")
        random_model(rm)
        # one die, mask-ROM weights and tables
        d = os.path.join(out, "one", "die0")
        os.makedirs(d)
        W, T, q, im = build(rm, tok, d, nb=2, ap=2, wpc=1, ppc=2)
        prompt = T.encode("Once upon a time")
        gold = golden_run(q, prompt, 10)
        rows, dt = C.simulate_board(os.path.join(out, "one"), [im], [d], prompt, 10, platform_dir=PLAT, mask_rom=True)
        assert [(g[0], g[1], g[2]) for g in gold] == [(r["pos"], r["tok"], r["best"]) for r in rows]
        assert all(r["cycles"][0] == cycles_per_token(W.cfg, 2, 2, r["pos"], wpc=1, ppc=2) for r in rows)
        print(f"1 die over SPI: {len(rows)} tokens bit-exact, CYCLES register = cycle model ({dt:.0f} s)")
        # the same die with ECC on its weight ROMs and 40 manufacturing defects (single inverted
        # bits) in them: still bit-exact, and the ECC register counts the corrected reads
        d2 = os.path.join(out, "ecc", "die0")
        os.makedirs(d2)
        write_images(im, d2)
        rows, dt = C.simulate_board(os.path.join(out, "ecc"), [im], [d2], prompt, 10, platform_dir=PLAT, mask_rom=True,
                                    rom_ecc=True, rom_faults=40)
        assert [(g[0], g[1], g[2]) for g in gold] == [(r["pos"], r["tok"], r["best"]) for r in rows]
        e = rows[-1]["ecc"][0]
        assert e["corrected"] > 0 and not e["uncorrectable"], e
        print(f"1 die, ECC weight ROMs with 40 defects: bit-exact, {e['corrected']} reads corrected ({dt:.0f} s)")
        # three dies on the link
        o3 = os.path.join(out, "three")
        ims, dirs = [], []
        for k, it in enumerate(S.split_evenly(q, 3)):
            im = compile_llm(q, items=it, nb=2, ap=2, wpc=1, ppc=1, rr=1)
            dk = os.path.join(o3, f"die_{k:02d}")
            os.makedirs(dk)
            write_images(im, dk)
            ims.append(im)
            dirs.append(dk)
        gold = S.golden_system(q, prompt[:2], 10)
        rows, dt = C.simulate_board(o3, ims, dirs, prompt[:2], 10, platform_dir=PLAT)
        assert [(g["tok"], g["best"]) for g in gold] == [(r["tok"], r["best"]) for r in rows]
        assert all(S.program_cycles(im, g["pos"], g["sels"], g["tin"]) == r["cycles"][k]
                   for g, r in zip(gold, rows) for k, im in enumerate(ims))
        print(f"3 dies on the serial link: {len(rows)} tokens bit-exact, every die cycle-exact ({dt:.0f} s)")
        # the same chain on the fast link: 32 lanes, forwarded clock, every die on its own clock phase
        o4 = os.path.join(out, "fast")
        dirs4 = []
        for k, im in enumerate(ims):
            dk = os.path.join(o4, f"die_{k:02d}")
            os.makedirs(dk)
            write_images(im, dk)
            dirs4.append(dk)
        rows, dt = C.simulate_board(o4, ims, dirs4, prompt[:2], 10, platform_dir=PLAT, lanes=32, fast=True,
                                    phase_ns=3.7)
        assert [(g["tok"], g["best"]) for g in gold] == [(r["tok"], r["best"]) for r in rows]
        assert all(S.program_cycles(im, g["pos"], g["sels"], g["tin"]) == r["cycles"][k]
                   for g, r in zip(gold, rows) for k, im in enumerate(ims))
        print(f"3 dies on the fast link (32 lanes, clocks 3.7 ns apart): bit-exact, cycle-exact ({dt:.0f} s)")
        # the same again with every die on its own PLL (x4): booted on the reference clock, then
        # switched over glitch-free by the host before the first token
        o5 = os.path.join(out, "pll")
        dirs5 = []
        for k, im in enumerate(ims):
            dk = os.path.join(o5, f"die_{k:02d}")
            os.makedirs(dk)
            write_images(im, dk)
            dirs5.append(dk)
        rows, dt = C.simulate_board(o5, ims, dirs5, prompt[:2], 10, platform_dir=PLAT, lanes=32, fast=True,
                                    phase_ns=3.7, pll_mult=4)
        assert [(g["tok"], g["best"]) for g in gold] == [(r["tok"], r["best"]) for r in rows]
        assert all(S.program_cycles(im, g["pos"], g["sels"], g["tin"]) == r["cycles"][k]
                   for g, r in zip(gold, rows) for k, im in enumerate(ims))
        print(f"3 dies on their own PLLs (x4) on the fast link: bit-exact, cycle-exact ({dt:.0f} s)")


if __name__ == "__main__":
    main(*sys.argv[1:])
