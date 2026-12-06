"""Sliding-window attention: layers that attend only to the last W positions keep their KV cache
as a ring of W entries. The generated RTL must match the integer model bit for bit (also long
after the windows have filled and wrapped around), the cycle models must be exact, and multi-die
systems with windowed layers must stay bit-exact.

    python tests/test_window.py stories260K.bin tok512.bin [steps]
"""
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mla_models import random_mla                                                   # noqa: E402
from hardwire.llm import multichip as M                                            # noqa: E402
from hardwire.llm import system as S                                               # noqa: E402
from hardwire.llm.compiler import compile_llm                                       # noqa: E402
from hardwire.llm.intmodel import IntLlama, Params                                  # noqa: E402
from hardwire.llm.model import FloatLlama, generate, load_model, save_model         # noqa: E402
from hardwire.llm.run_chip import build, golden_run, simulate                       # noqa: E402


def windowed(src, dst, windows):
    W = load_model(src)
    W.cfg.layer_windows = tuple(windows)
    save_model(dst, W)
    return dst


def check(model, tok, steps, nb, ap, rr=1, ppc=1, wpc=1, mask_rom=False, label=""):
    out = tempfile.mkdtemp(prefix="win_")
    W, T, q, im = build(model, tok, out, Params(), nb=nb, ap=ap, wpc=wpc, ppc=ppc, rr=rr)
    gold = golden_run(q, [1], steps)
    chip, _ = simulate(out, im, [1], steps, mask_rom=mask_rom)
    shutil.rmtree(out, ignore_errors=True)
    mism = sum(1 for g, c in zip(gold, chip) if g != c[:3]) + abs(len(gold) - len(chip))
    ops = [o for b in M.blocks(M.load_shape(model)) for o in b.ops]
    cfg = dict(banks=nb, rows=rr, heads=ap, wpc=wpc, ppc=ppc)
    exact = all(M.die_cycles(ops, cfg, c[0]) == c[3] and S.program_cycles(im, c[0]) == c[3] for c in chip)
    print(f"{label}: windows {W.cfg.layer_windows}, banks={nb} heads={ap} rows={rr} ppc={ppc}"
          f"{' mask-ROM' if mask_rom else ''}: {len(chip)} tokens {'bit-exact' if mism == 0 else f'{mism} MISMATCHES'}, "
          f"cycle models {'exact' if exact else 'WRONG'}, KV cache {im.stats['kv_cache_bits'] // 8:,} bytes", flush=True)
    return mism == 0 and exact


def float_vs_int(model, steps=48):
    W = load_model(model)
    f = FloatLlama(W)
    toks = [1] + generate(FloatLlama(W), [1], steps)
    q = IntLlama(W, [[1], [1, 5, 9]], Params())
    agree = sum(int(np.argmax(f.forward(t, p)) == np.argmax(q.step(t, p))) for p, t in enumerate(toks[:-1]))
    print(f"float vs integer model ({os.path.basename(model)}): same next token at {agree} of {len(toks) - 1} positions")
    return agree >= 0.8 * (len(toks) - 1)


def system(model, tok, steps, n_dies):
    W = load_model(model)
    q = IntLlama(W, [[1], [1, 5, 9]], Params())
    items = S.split_evenly(q, n_dies)
    out = tempfile.mkdtemp(prefix="winsys_")
    cfgs = [dict(nb=4, ap=2, rr=1, ppc=2)] * len(items)
    ims = S.build_system(q, items, out, cfgs)
    r = S.verify(q, ims, out, [1], steps)
    shutil.rmtree(out, ignore_errors=True)
    ok = r["mismatches"] == 0 and r["cycle_model_exact"]
    print(f"{len(items)}-die system, windows {W.cfg.layer_windows}: {r['tokens']} tokens "
          f"{'bit-exact' if r['mismatches'] == 0 else 'MISMATCHES'}, cycle model "
          f"{'exact' if r['cycle_model_exact'] else 'WRONG'}", flush=True)
    return ok


def main(base, tok, steps=40):
    d = tempfile.mkdtemp(prefix="win_models_")
    allw = windowed(base, os.path.join(d, "all8.npz"), [8] * 5)
    mixed = windowed(base, os.path.join(d, "mixed.npz"), [8, 0, 16, 0, 4])
    mla = random_mla(os.path.join(d, "mla.npz"), seed=4)
    mla = windowed(mla, os.path.join(d, "mla_win.npz"), [8, 0])
    ok = [float_vs_int(allw), float_vs_int(mixed),
          check(allw, tok, steps, 1, 1, label="every layer windowed"),
          check(allw, tok, steps, 4, 2, rr=2, ppc=2, label="every layer windowed"),
          check(mixed, tok, steps, 4, 4, ppc=4, label="local / global layers"),
          check(mixed, tok, steps, 8, 2, rr=2, ppc=2, label="local / global layers"),
          check(mla, tok, steps, 4, 2, ppc=2, label="latent attention, windowed"),
          check(mixed, tok, 20, 4, 2, ppc=2, mask_rom=True, label="local / global layers"),
          system(mixed, tok, 24, 3)]
    shutil.rmtree(d, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(main(a[0], a[1], int(a[2]) if len(a) > 2 else 40))
