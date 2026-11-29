"""Mixture-of-experts chips: the generated RTL must match the integer model bit for bit, and the
cycle model must match the simulation exactly.

    python tests/test_moe_chip.py stories260K.bin tok512.bin [steps]

Models: an upcycled stories260K (8 experts, top-2) and random models covering shared experts,
expert counts that are not powers of two, top-1 / top-3 routing and ternary weights.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.llm import multichip as M                                     # noqa: E402
from hardwire.llm.intmodel import Params                                    # noqa: E402
from hardwire.llm.model import (LlamaConfig, LlamaWeights, load_llama2c, save_model,  # noqa: E402
                                upcycle)
from hardwire.llm.run_chip import build, golden_run, simulate               # noqa: E402


def random_moe(path, dim=64, hid=96, layers=2, heads=4, kvh=2, vocab=512, seq=64, E=4, k=2, shared=1, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda *s: (rng.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    kv = dim * kvh // heads
    d = dict(tok_emb=f(vocab, dim), rms_att=1 + 0.1 * f(layers, dim), wq=f(layers, dim, dim),
             wk=f(layers, kv, dim), wv=f(layers, kv, dim), wo=f(layers, dim, dim), rms_ffn=1 + 0.1 * f(layers, dim),
             w1=f(layers, E, hid, dim), w2=f(layers, E, dim, hid), w3=f(layers, E, hid, dim), wr=f(layers, E, dim),
             rms_final=1 + 0.1 * f(dim))
    if shared:
        d.update(ws1=f(layers, shared, hid, dim), ws2=f(layers, shared, dim, hid), ws3=f(layers, shared, hid, dim))
    d["wcls"] = d["tok_emb"]
    cfg = LlamaConfig(dim, hid, layers, heads, kvh, vocab, seq, n_experts=E, top_k=k, n_shared=shared)
    save_model(path, LlamaWeights(cfg, d))
    return path


def check(model, tok, steps, nb, ap, rr=1, ppc=1, wbits=8, mask_rom=False, label=""):
    out = tempfile.mkdtemp(prefix="moe_")
    W, T, q, im = build(model, tok, out, Params(WB=wbits), nb=nb, ap=ap, ppc=ppc, rr=rr)
    gold = golden_run(q, [1], steps)
    chip, _ = simulate(out, im, [1], steps, mask_rom=mask_rom)
    mism = sum(1 for g, c in zip(gold, chip) if g != c[:3]) + abs(len(gold) - len(chip))
    s = M.load_shape(model)
    ops = [o for b in M.blocks(s) for o in b.ops]
    cfg = dict(banks=nb, rows=rr, heads=ap, wpc=1, ppc=ppc)
    exact = all(M.die_cycles(ops, cfg, c[0]) == c[3] for c in chip)
    c = W.cfg
    print(f"{label or os.path.basename(model)}: {c.n_experts} experts top-{c.top_k} +{c.n_shared} shared, "
          f"{wbits}-bit, banks={nb} heads={ap} rows={rr} ppc={ppc}{' mask-ROM' if mask_rom else ''}: "
          f"{len(chip)} tokens {'bit-exact' if mism == 0 else f'{mism} MISMATCHES'}, "
          f"{np.mean([x[3] for x in chip]):.0f} cycles/token (cycle model {'exact' if exact else 'WRONG'})", flush=True)
    return mism == 0 and exact


def main(model, tok, steps=12):
    d = tempfile.mkdtemp(prefix="moe_models_")
    up = os.path.join(d, "stories260K_moe8.npz")
    save_model(up, upcycle(load_llama2c(model), 8, 2, 0.02))
    ok = [check(up, tok, steps, 4, 2, label="stories260K-MoE"),
          check(up, tok, steps, 16, 8, rr=2, ppc=4, label="stories260K-MoE")]
    r1 = random_moe(os.path.join(d, "r1.npz"), E=4, k=2, shared=1, seed=1)
    r2 = random_moe(os.path.join(d, "r2.npz"), E=5, k=1, shared=0, seed=2)
    r3 = random_moe(os.path.join(d, "r3.npz"), E=7, k=3, shared=2, seed=3)
    r4 = random_moe(os.path.join(d, "r4.npz"), E=20, k=4, shared=0, hid=32, seed=4)   # top-k needs 3 scan cycles
    ok += [check(r1, tok, steps, 1, 1, label="random"), check(r1, tok, steps, 8, 4, rr=4, ppc=2, label="random"),
           check(r2, tok, steps, 3, 2, label="random"), check(r3, tok, steps, 4, 4, rr=2, label="random"),
           check(r4, tok, steps, 2, 2, label="random"), check(r4, tok, steps, 4, 2, rr=2, label="random"),
           check(r1, tok, steps, 4, 2, wbits=2, label="random ternary"),
           check(r1, tok, 6, 4, 2, mask_rom=True, label="random")]
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(main(a[0], a[1], int(a[2]) if len(a) > 2 else 12))
