"""Multi-head latent attention (DeepSeek-V3 / Kimi K2) chips: the generated RTL must match the
integer model bit for bit, the cycle model must match the simulation exactly, and the integer
model must follow the float model.

    python tests/test_mla_chip.py tok512.bin [steps]

Models: random MLA models with and without query compression, with mixture-of-experts FFNs
(a small Kimi-K2-like layer: MLA + shared expert + routed experts) and with ternary weights.
"""
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mla_models import random_mla                                           # noqa: E402
from hardwire.llm import multichip as M                                     # noqa: E402
from hardwire.llm.intmodel import Params                                    # noqa: E402
from hardwire.llm.model import FloatLlama, generate, load_model             # noqa: E402
from hardwire.llm.run_chip import build, golden_run, simulate               # noqa: E402


def check(model, tok, steps, nb, ap, rr=1, ppc=1, wpc=1, wbits=8, mask_rom=False, label=""):
    out = tempfile.mkdtemp(prefix="mla_")
    W, T, q, im = build(model, tok, out, Params(WB=wbits), nb=nb, ap=ap, wpc=wpc, ppc=ppc, rr=rr)
    gold = golden_run(q, [1], steps)
    chip, _ = simulate(out, im, [1], steps, mask_rom=mask_rom)
    mism = sum(1 for g, c in zip(gold, chip) if g != c[:3]) + abs(len(gold) - len(chip))
    s = M.load_shape(model)
    ops = [o for b in M.blocks(s) for o in b.ops]
    cfg = dict(banks=nb, rows=rr, heads=ap, wpc=wpc, ppc=ppc)
    pred = [M.die_cycles(ops, cfg, c[0]) for c in chip]
    exact = all(p == c[3] for p, c in zip(pred, chip))
    shutil.rmtree(out, ignore_errors=True)
    c = W.cfg
    print(f"{label}: MLA q_lora={c.q_lora} kv_lora={c.kv_lora} rope={c.rope_dim} heads={c.n_heads}"
          f"{f', {c.n_experts} experts top-{c.top_k}' if c.moe else ''}, {wbits}-bit, banks={nb} heads={ap} "
          f"rows={rr} wpc={wpc} ppc={ppc}{' mask-ROM' if mask_rom else ''}: {len(chip)} tokens "
          f"{'bit-exact' if mism == 0 else f'{mism} MISMATCHES'}, {np.mean([x[3] for x in chip]):.0f} cycles/token "
          f"(cycle model {'exact' if exact else f'WRONG {pred[:3]} vs {[x[3] for x in chip[:3]]}'})", flush=True)
    return mism == 0 and exact


def float_vs_int(model, steps=24, need=0.8):
    """teacher-forced on the float model's own greedy text: how often both pick the same next token"""
    from hardwire.llm.intmodel import IntLlama
    W = load_model(model)
    f = FloatLlama(W)
    toks = [1] + generate(FloatLlama(W), [1], steps)
    q = IntLlama(W, [[1], [1, 5, 9]], Params())
    agree = sum(int(np.argmax(f.forward(t, p)) == np.argmax(q.step(t, p))) for p, t in enumerate(toks[:-1]))
    n = len(toks) - 1
    print(f"float vs integer model: same next token at {agree} of {n} positions")
    return agree >= need * n


def main(tok, steps=12):
    d = tempfile.mkdtemp(prefix="mla_models_")
    m1 = random_mla(os.path.join(d, "m1.npz"), seed=1)
    m2 = random_mla(os.path.join(d, "m2.npz"), q_lora=0, heads=2, kv_lora=48, rope=8, nope=24, vd=8, seed=2)
    m3 = random_mla(os.path.join(d, "m3.npz"), E=6, k=2, shared=1, hid=32, seed=3)       # Kimi-K2-like layer
    ok = [float_vs_int(m1),
          check(m1, tok, steps, 1, 1, label="random"),
          check(m1, tok, steps, 8, 2, rr=2, ppc=2, wpc=2, label="random"),
          check(m2, tok, steps, 4, 2, rr=4, label="random, no q compression"),
          check(m3, tok, steps, 4, 4, rr=2, label="random MLA+MoE"),
          check(m1, tok, steps, 4, 2, wbits=2, label="random ternary"),
          check(m1, tok, 6, 4, 2, mask_rom=True, label="random")]
    # Kimi K2 / DeepSeek-V3 layer structure: a leading dense layer, then expert layers with a wider
    # dense FFN than the experts, sigmoid routing with selection bias and a routed scaling factor;
    # DeepSeek-V3 adds group-limited routing; one model without gate normalization
    kimi = random_mla(os.path.join(d, "kimi.npz"), layers=3, E=8, k=2, shared=1, hid=64, moe_hid=32, first_dense=1,
                      router="sigmoid", route_scale=2.5, bias=0.05, seed=5)
    dsv3 = random_mla(os.path.join(d, "dsv3.npz"), layers=3, E=16, k=3, shared=1, hid=64, moe_hid=16, first_dense=1,
                      router="sigmoid", route_scale=2.5, bias=0.05, n_group=4, topk_group=2, seed=6)
    nn = random_mla(os.path.join(d, "nonorm.npz"), layers=2, E=6, k=2, hid=32, router="sigmoid", norm_topk=False,
                    bias=0.1, seed=7)
    # random routers sit close to ties, so float and integer pick different experts more often than trained ones
    ok += [float_vs_int(kimi, need=0.6), float_vs_int(dsv3, need=0.6),
           check(kimi, tok, steps, 4, 2, label="Kimi-K2-like"), check(kimi, tok, steps, 8, 4, rr=2, label="Kimi-K2-like"),
           check(dsv3, tok, steps, 4, 2, label="DeepSeek-V3-like (groups)"),
           check(dsv3, tok, steps, 8, 4, rr=2, ppc=2, label="DeepSeek-V3-like (groups)"),
           check(nn, tok, steps, 2, 1, label="sigmoid, no gate normalization"),
           check(kimi, tok, steps, 4, 2, wbits=2, label="Kimi-K2-like ternary"),
           check(kimi, tok, 6, 4, 2, mask_rom=True, label="Kimi-K2-like")]
    shutil.rmtree(d, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(main(a[0], int(a[1]) if len(a) > 1 else 12))
