"""Design-space planner for the banked LLM engine.

Given a model, it predicts cycles per token for any (banks NB, heads in parallel AP,
words/positions per cycle WPC/PPC, activation rows per cycle R),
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
    bank_row=57527,          # extra per activation row in a bank (synthesized R=4 bank: 0.311 mm^2)
    vec_slice=1.415e6,       # one more 8-lane vector slice (norm, SiLU, RoPE, embedding) per extra row
    rom_um2_per_bit=0.56,    # hardwire.rom: via-programmed 1T array (0.42 um^2/bit at 256-row segments,
                             # DRC-checked layout) + synthesized decode/mux/output (0.09) + wordline drivers
                             # (0.06), measured on a 4096 x 64 bank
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


def cycles_per_token(cfg, nb: int, ap: int, pos: int, overhead: int = 0, wpc: int = 1, ppc: int = 1,
                     rr: int = 1) -> int:
    """Exact cycle count of one token at position pos (matches the RTL state machine)."""
    d, kv, hid, L, V = cfg.dim, cfg.kv_dim, cfg.hidden_dim, cfg.n_layers, cfg.vocab_size
    hs = cfg.head_size
    HW, NPASS = hs // 8, cfg.n_heads // ap
    vec = lambda n: -(-n // (8 * rr))                      # cycles for an n-value vector op
    mv = lambda rows, cols: (-(-rows // nb)) * vec(cols) + 1
    norm = 2 * vec(d) + 1
    attn = NPASS * (ap * HW + 2 * (pos // ppc + 1) * (HW // wpc) + 32 + ap * hs // 8)
    hidp = -(-hid // 8) * 8
    layer = (norm + 1) + (mv(d, d) + 1) + (mv(kv, d) + 1) * 2 + (vec(d) + 1) + (vec(kv) + 1) + (kv // 8 + 1) \
        + (attn + 1) + (mv(d, d) + 1) + (norm + 1) + (mv(hid, d) + 1) * 2 + (vec(hidp) + 1) + (mv(d, hidp) + 1)
    total = 1 + (vec(d) + 1) + L * layer + (norm + 1) + (mv(V, d) + 1) + 2
    return total + overhead


def mean_cycles(cfg, nb, ap, n_tokens=None, wpc=1, ppc=1, rr=1):
    """average over a full context"""
    n = n_tokens or cfg.seq_len
    return sum(cycles_per_token(cfg, nb, ap, p, wpc=wpc, ppc=ppc, rr=rr) for p in range(0, n, max(1, n // 64))) / \
        len(range(0, n, max(1, n // 64)))


def breakdown(cfg, nb, ap, pos, wpc=1, ppc=1, rr=1):
    """cycles per token split into matrix work, attention, and vector (elementwise) work"""
    d, kv, hid, L, V, hs = cfg.dim, cfg.kv_dim, cfg.hidden_dim, cfg.n_layers, cfg.vocab_size, cfg.head_size
    HW, NPASS = hs // 8, cfg.n_heads // ap
    hidp = -(-hid // 8) * 8
    vec = lambda n: -(-n // (8 * rr))
    mv = lambda rows, cols: (-(-rows // nb)) * vec(cols) + 2
    matrix = L * (2 * mv(d, d) + 2 * mv(kv, d) + 2 * mv(hid, d) + mv(d, hidp)) + mv(V, d)
    attention = L * (NPASS * (ap * HW + 2 * (pos // ppc + 1) * (HW // wpc) + 32 + ap * hs // 8) + 1)
    total = cycles_per_token(cfg, nb, ap, pos, wpc=wpc, ppc=ppc, rr=rr)
    return dict(matrix=matrix, attention=attention, vector=total - matrix - attention, total=total)


def memory_bits(cfg, wbits=8, ab=12, nb=1):
    c = cfg
    rows_cols = [(c.dim, c.dim), (c.kv_dim, c.dim), (c.kv_dim, c.dim), (c.dim, c.dim),
                 (c.hidden_dim, c.dim), (c.hidden_dim, c.dim), (c.dim, c.hidden_dim)]
    pad = lambda r, k: (-(-r // nb) * nb) * (-(-k // 8) * 8)
    # layer weights are packed at 2/4/8 bits per weight; the classifier/embedding ROM stays int8
    lane = 2 if wbits <= 2 else 4 if wbits <= 4 else 8
    rom = c.n_layers * sum(pad(r, k) for r, k in rows_cols) * lane + pad(c.vocab_size, c.dim) * 8
    kv = 2 * c.n_layers * c.seq_len * c.kv_dim * ab
    return dict(weight_rom_bits=rom, kv_sram_bits=kv)


def area_um2(cfg, nb, ap, wbits=8, ab=12, wpc=1, ppc=1, rr=1):
    m = memory_bits(cfg, wbits, ab, 1)   # real weights only: idle bank lanes need no ROM cells
    # a head unit's multipliers scale with the words it handles per cycle (upper bound)
    lane = 2 if wbits <= 2 else 4 if wbits <= 4 else 8
    bank = AREA.get("bank_rq", 70499) + AREA.get(f"lane{lane}", AREA["bank_unit"] - 70499) * (1 + (rr - 1) * 0.845)
    logic = AREA["core_fixed"] + nb * bank \
        + (rr - 1) * AREA["vec_slice"] + ap * wpc * ppc * AREA["head_unit"]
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
    ppcs = [p for p in (1, 2, 4, 8, 16, 32) if cfg.seq_len % p == 0]
    for nb in nbs:
        if nb > max(cfg.vocab_size, cfg.hidden_dim) or nb > 16384:
            break
        for ap in aps:
            for wpc in wpcs:
                for ppc in ppcs:
                  for rr in (1, 2, 4, 8):
                    if rr > 1 and 8 * rr > cfg.dim:
                        break
                    cyc = mean_cycles(cfg, nb, ap, n_tokens, wpc, ppc, rr)
                    a = area_um2(cfg, nb, ap, wbits, wpc=wpc, ppc=ppc, rr=rr)
                    out.append(dict(banks=nb, heads=ap, wpc=wpc, ppc=ppc, rows=rr, cycles=round(cyc),
                                    tokens_per_s=clock_mhz * 1e6 / cyc, area_mm2=a["total"] / 1e6,
                                    logic_mm2=a["logic"] / 1e6, rom_mm2=a["rom"] / 1e6, kv_mm2=a["kv_sram"] / 1e6))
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
        print(f"banks {r['banks']:5d} heads {r['heads']:3d} words/cycle {r['wpc']} positions/cycle {r['ppc']:2d} rows {r['rows']}: "
              f"{r['tokens_per_s']:10,.0f} tok/s  "
              f"{r['area_mm2']:7.1f} mm2 (logic {r['logic_mm2']:.1f}, ROM {r['rom_mm2']:.1f}, KV {r['kv_mm2']:.1f})")
    if a.target_tps:
        print("plan:", plan(cfg, a.target_tps, a.clock_mhz, a.wbits))


if __name__ == "__main__":
    main()
