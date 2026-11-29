"""Multi-chip planner checks.

    python tests/test_multichip.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.llm import multichip as M, planner as P   # noqa: E402

# published parameter counts (billions)
PUBLISHED = {"llama-3.2-1b": 1.24, "llama-3.1-8b": 8.03, "llama-3.1-70b": 70.6, "llama-3.1-405b": 405.8,
             "mixtral-8x7b": 46.7, "deepseek-v3": 671.0, "kimi-k2": 1026.0}


def main():
    for k, b in PUBLISHED.items():
        n = M.n_params(M.PRESETS[k]) / 1e9
        assert abs(n - b) / b < 0.01, (k, n, b)
    print("parameter counts match the published models")
    n = 0
    for name in ("stories260K", "stories15M", "stories110M", "llama-1B"):
        s, c = M.PRESETS[name], P.preset(name)
        ops = [o for b in M.blocks(s) for o in b.ops]
        for nb in (1, 8, 64, 512):
            for rr in (1, 2, 4, 8):
                for ap in (a for a in (1, 2, 4, 8) if c.n_heads % a == 0):
                    for wpc in (w for w in (1, 2, 4, 8) if (c.head_size // 8) % w == 0):
                        for ppc in (1, 4, 8):
                            for pos in (0, 37, 200):
                                cfg = dict(banks=nb, rows=rr, heads=ap, wpc=wpc, ppc=ppc)
                                assert M.die_cycles(ops, cfg, pos) == P.cycles_per_token(
                                    c, nb, ap, pos, wpc=wpc, ppc=ppc, rr=rr)
                                n += 1
    print(f"{n} configurations: per-die cycle model identical to the exact single-chip model")
    for spec, node, wb, maxd in (("stories260K", "ihp130", 8, 800), ("llama-3.1-8b", "n7", 4, 800),
                                 ("kimi-k2", "n5", 4, 800), ("deepseek-v3", "n3", 2, 600)):
        s = M.load_shape(spec)
        p = M.plan(s, node, wb, max_die_mm2=maxd)
        lane = 2 if wb <= 2 else 4 if wb <= 4 else 8
        expect = sum(b.weights * (8 if b.head else lane) for b in M.blocks(s))
        got = sum(d.rom_bits for d in p.dies)
        assert abs(got - expect) / expect < 1e-3, (spec, got, expect)
        assert max(d.area["total_mm2"] for d in p.dies) <= maxd + 1e-6
        print(f"{spec} on {node}: {len(p.dies)} dies, all weights placed, every die <= {maxd} mm², "
              f"{p.totals['tokens_per_s_one_user']:,.0f} tokens/s")
    print("OK")


if __name__ == "__main__":
    main()
