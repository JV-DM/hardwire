"""Design-space planner for the banked LLM engine.

Given a model, it predicts cycles per token for any (banks NB, heads in parallel AP),
estimates silicon area from measured unit areas, and picks the smallest
configuration that meets a target speed.

    python -m hardwire.llm.planner model.bin --clock-mhz 50 --target-tps 5000

Cycle model: mirrors the engine's state machine instruction by instruction
(validated against RTL simulation). Area model: a fixed core (control, norm,
rope, softmax tables, SiLU, activation registers) + NB bank units + AP head
units + memories. Unit areas come from synthesis of the same datapaths in
IHP SG13G2; memory densities are stated assumptions.
"""
from __future__ import annotations

import argparse
import json
import math
import os

# ---- measured / assumed constants (IHP SG13G2 130 nm), um^2
AREA = dict(
    core_fixed=3.34e6,       # synthesized core with 1 bank + 1 head = 3.77 mm^2, minus those two units
    bank_unit=0.138e6,       # synthesized: 8-lane MAC + accumulator + requantization
    head_unit=None,          # filled from units.json when available
    rom_um2_per_bit=1.5,     # mask ROM estimate (no open ROM compiler for SG13G2); range ~1-2
    sram_um2_per_bit=3.75,   # IHP SRAM macro (RM_IHPSG13_1P_2048x64), measured from its LEF
)
_UNITS = os.path.join(os.path.dirname(__file__), "units_sg13g2.json")
if os.path.exists(_UNITS):
    AREA.update({k: v for k, v in json.load(open(_UNITS)).items()})
if AREA["head_unit"] is None:
    AREA["head_unit"] = 0.10e6


# shapes of known models (no weights needed for planning)
PRESETS = {
    "stories260K": dict(dim=64, hidden_dim=172, n_layers=5, n_heads=8, n_kv_heads=4, vocab_size=512, seq_len=512),
    "stories15M": dict(dim=288, hidden_dim=768, n_layers=6, n_heads=6, n_kv_heads=6, vocab_size=32000, seq_len=256),
    "stories42M": dict(dim=512, hidden_dim=1376, n_layers=8, n_heads=8, n_kv_heads=8, vocab_size=32000, seq_len=1024),
    "stories110M": dict(dim=768, hidden_dim=2048, n_layers=12, n_heads=12, n_kv_heads=12, vocab_size=32000, seq_len=1024),
    "llama-1B": dict(dim=2048, hidden_dim=8192, n_layers=16, n_heads=32, n_kv_heads=8, vocab_size=128256, seq_len=2048),
}


def preset(name, seq_len=None):
    from .model import LlamaConfig
    d = dict(PRESETS[name])
    if seq_len:
        d["seq_len"] = seq_len
    return LlamaConfig(**d)


def n_params(cfg):
    c = cfg
    return c.vocab_size * c.dim + c.n_layers * (2 * c.dim * c.dim + 2 * c.dim * c.kv_dim + 3 * c.dim * c.hidden_dim)


def cycles_per_token(cfg, nb: int, ap: int, pos: int, overhead: int = 0, wpc: int = 1) -> int:
    """Exact cycle count of one token at position pos (matches the RTL state machine)."""
    d, kv, hid, L, V = cfg.dim, cfg.kv_dim, cfg.hidden_dim, cfg.n_layers, cfg.vocab_size
    hs = cfg.head_size
    HW, NPASS = hs // 8, cfg.n_heads // ap
    cw = lambda cols: -(-cols // 8)
    mv = lambda rows, cols: (-(-rows // nb)) * cw(cols) + 1
    norm = 2 * (d // 8) + 1                        # 8 lanes: sum of squares, then normalize
    attn = NPASS * (ap * HW + 2 * (pos + 1) * (HW // wpc) + 32 + ap * hs // 8)
    layer = (norm + 1) + (mv(d, d) + 1) + (mv(kv, d) + 1) * 2 + (d // 8 + 1) + (kv // 8 + 1) + (kv // 8 + 1) \
        + (attn + 1) + (mv(d, d) + 1) + (norm + 1) + (mv(hid, d) + 1) * 2 + (cw(hid) + 1) + (mv(d, hid) + 1)
    total = 1 + (d // 8 + 1) + L * layer + (norm + 1) + (mv(V, d) + 1) + 2
    return total + overhead


def mean_cycles(cfg, nb, ap, n_tokens=None, wpc=1):
    """average over a full context (cycles grow linearly with position, so the mean is exact)"""
    n = n_tokens or cfg.seq_len
    return (cycles_per_token(cfg, nb, ap, 0, wpc=wpc) + cycles_per_token(cfg, nb, ap, n - 1, wpc=wpc)) / 2


def memory_bits(cfg, wbits=8, ab=12, nb=1):
    c = cfg
    rows_cols = [(c.dim, c.dim), (c.kv_dim, c.dim), (c.kv_dim, c.dim), (c.dim, c.dim),
                 (c.hidden_dim, c.dim), (c.hidden_dim, c.dim), (c.dim, c.hidden_dim)]
    pad = lambda r, k: (-(-r // nb) * nb) * (-(-k // 8) * 8)
    w = c.n_layers * sum(pad(r, k) for r, k in rows_cols) + pad(c.vocab_size, c.dim)
    # the engine stores weights in 8-bit lanes; low-bit weights could be packed (wbits per weight)
    rom = w * wbits
    kv = 2 * c.n_layers * c.seq_len * c.kv_dim * ab
    return dict(weight_rom_bits=rom, kv_sram_bits=kv)


def area_um2(cfg, nb, ap, wbits=8, ab=12, wpc=1):
    m = memory_bits(cfg, wbits, ab, 1)   # real weights only: idle bank lanes need no ROM cells
    # a head unit's multipliers scale with the words it handles per cycle (upper bound)
    logic = AREA["core_fixed"] + nb * AREA["bank_unit"] + ap * wpc * AREA["head_unit"]
    rom = m["weight_rom_bits"] * AREA["rom_um2_per_bit"]
    sram = m["kv_sram_bits"] * AREA["sram_um2_per_bit"]
    return dict(logic=logic, rom=rom, kv_sram=sram, total=logic + rom + sram)


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def sweep(cfg, clock_mhz=50.0, wbits=8, n_tokens=None):
    out = []
    nbs = [2 ** k for k in range(0, 15)]
    aps = _divisors(cfg.n_heads)
    wpcs = _divisors(cfg.head_size // 8)
    for nb in nbs:
        if nb > max(cfg.vocab_size, cfg.hidden_dim) or nb > 16384:
            break
        for ap in aps:
            for wpc in wpcs:
                cyc = mean_cycles(cfg, nb, ap, n_tokens, wpc)
                a = area_um2(cfg, nb, ap, wbits, wpc=wpc)
                out.append(dict(banks=nb, heads=ap, wpc=wpc, cycles=round(cyc), tokens_per_s=clock_mhz * 1e6 / cyc,
                                area_mm2=a["total"] / 1e6, logic_mm2=a["logic"] / 1e6, rom_mm2=a["rom"] / 1e6,
                                kv_mm2=a["kv_sram"] / 1e6))
    return out


def pareto(rows):
    rows = sorted(rows, key=lambda r: (r["area_mm2"], -r["tokens_per_s"]))
    front, best = [], 0
    for r in rows:
        if r["tokens_per_s"] > best * 1.02:
            front.append(r)
            best = r["tokens_per_s"]
    return front


def plan(cfg, target_tps, clock_mhz=50.0, wbits=8):
    ok = [r for r in sweep(cfg, clock_mhz, wbits) if r["tokens_per_s"] >= target_tps]
    return min(ok, key=lambda r: r["area_mm2"]) if ok else None


def main(argv=None):
    from .model import load_llama2c
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("model", help="llama2.c .bin file, or a preset: " + ", ".join(PRESETS))
    ap_.add_argument("--context", type=int, default=None, help="override the context length")
    ap_.add_argument("--clock-mhz", type=float, default=50.0)
    ap_.add_argument("--target-tps", type=float, default=None)
    ap_.add_argument("--wbits", type=int, default=8)
    a = ap_.parse_args(argv)
    cfg = preset(a.model, a.context) if a.model in PRESETS else load_llama2c(a.model).cfg
    if a.context:
        cfg.seq_len = a.context
    print(f"{n_params(cfg) / 1e6:.2f}M parameters, context {cfg.seq_len}, {a.wbits}-bit weights, {a.clock_mhz:.0f} MHz")
    for r in pareto(sweep(cfg, a.clock_mhz, a.wbits)):
        print(f"banks {r['banks']:5d} heads {r['heads']:3d} words/cycle {r['wpc']}: {r['tokens_per_s']:10,.0f} tok/s  "
              f"{r['area_mm2']:7.1f} mm2 (logic {r['logic_mm2']:.1f}, ROM {r['rom_mm2']:.1f}, KV {r['kv_mm2']:.1f})")
    if a.target_tps:
        print("plan:", plan(cfg, a.target_tps, a.clock_mhz, a.wbits))


if __name__ == "__main__":
    main()
