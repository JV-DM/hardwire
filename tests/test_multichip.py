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
    # wafer-scale: one base layout, every region the same footprint, Kimi K2 ternary fits one wafer
    p = M.plan(M.load_shape("kimi-k2"), "n3", 2, wafer=True)
    w = p.wafer
    assert w["fits"] and w["fields_on_wafer"] >= w["regions_used"]
    assert len({json_cfg(d.config) for d in p.dies}) == 1
    assert len({round(d.area["total_mm2"], 6) for d in p.dies}) == 1
    assert 0 < w["yield_estimate"] < 1 and p.totals["power_w_busy"] > p.totals["leakage_w"]
    fields = M.wafer_fields()
    r = M.WAFER["diameter_mm"] / 2 - M.WAFER["edge_exclusion_mm"]
    assert all((abs(x) + 13) ** 2 + (abs(y) + 16.5) ** 2 <= r * r + 1e-6 for x, y in fields)
    print(f"wafer: kimi-k2 ternary at 3 nm on {w['regions_used']} of {w['fields_on_wafer']} fields, "
          f"estimated yield {100 * w['yield_estimate']:.0f}%")
    # several long-context users: KV cache in HBM beside the dies instead of on-chip SRAM
    s1m = M.load_shape("kimi-k2", 1048576)
    sr = M.plan(s1m, "n3", 2, users=1)
    hb = M.plan(s1m, "n3", 2, users=32, kv_mem="hbm")
    t = hb.totals
    assert t["kv_mm2"] == 0 and t["hbm_stacks"] > 0 and t["dies"] < sr.totals["dies"]
    assert abs(t["hbm_kv_gb"] - 32 * sr.totals["kv_bits"] / 8e9) / t["hbm_kv_gb"] < 0.01
    assert t["tokens_per_s_all_users"] > 4 * sr.totals["tokens_per_s_all_users"]
    assert all(d.hbm_stacks * M.HBM["gb"] * 8e9 >= d.kv_ext_bits for d in hb.dies)
    print(f"kimi-k2 at 1M tokens, 3 nm: on-chip cache, 1 user: {sr.totals['dies']} dies, "
          f"{sr.totals['tokens_per_s_all_users']:.0f} tokens/s; HBM cache, 32 users: {t['dies']} dies + "
          f"{t['hbm_stacks']} stacks, {t['tokens_per_s_all_users']:,.0f} tokens/s "
          f"({t['tokens_per_s_one_user']:.0f} per user)")
    print("OK")


def json_cfg(c):
    return tuple(sorted(c.items()))


if __name__ == "__main__":
    main()
