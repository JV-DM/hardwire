"""Multi-chip planner: split one hardwired LLM across as many dies as it needs.

A model too large for one die is cut into pipeline stages (consecutive layers per die).
A layer too large for one die is split further: a mixture-of-experts layer puts groups of
experts on several dies (expert parallel), and a huge dense matrix is split by rows
(tensor parallel). Weights never move; only the activation vector (dim x 20 bits) crosses
from die to die.

For every die the planner sizes the same engine the compiler generates (banks NB, rows R,
heads AP, words WPC, positions PPC) to make it as fast as possible in the area that is
left after its weights and KV cache, then reports dies, area, speed and link traffic.

    python -m hardwire.llm.multichip kimi-k2 --node n5 --wbits 2 --context 8192

Cycle model: the same instruction-level model as `planner.cycles_per_token`, exact for the
generated engine on dense and mixture-of-experts Llama layers (tested against RTL simulation);
multi-head latent attention (MLA) included. Areas: IHP SG13G2 130 nm values are measured (see results/); other nodes are scaled
estimates with the assumptions written in NODES.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import planner as P

# ------------------------------------------------------------------ process nodes
# rom / sram: um^2 per bit including periphery; logic: area factor vs IHP 130 nm.
# 130 nm is measured (mask ROM generator, IHP SRAM macro LEF, synthesized engine units).
# The others are estimates: ROM = 1T NOR cell from published contacted-poly / metal pitches
# plus ~30% periphery; SRAM = published high-density macro densities; logic = published
# standard-cell density ratios; clocks are conservative targets for this simple engine.
NODES = {
    "ihp130": dict(label="IHP SG13G2 130 nm", rom=0.56, sram=3.75, logic=1.0, clock_mhz=50.0,
                   io_mm2=4.0, measured=True),
    "n28": dict(label="28 nm (estimate)", rom=0.060, sram=0.25, logic=1 / 18, clock_mhz=500.0,
                io_mm2=6.0, measured=False),
    "n7": dict(label="7 nm (estimate)", rom=0.015, sram=0.060, logic=1 / 120, clock_mhz=1000.0,
               io_mm2=8.0, measured=False),
    "n5": dict(label="5 nm (estimate)", rom=0.011, sram=0.045, logic=1 / 180, clock_mhz=1200.0,
               io_mm2=8.0, measured=False),
    "n3": dict(label="3 nm (estimate)", rom=0.009, sram=0.040, logic=1 / 250, clock_mhz=1500.0,
               io_mm2=8.0, measured=False),
}

# chip-to-chip links: latency per hop and payload bandwidth
LINKS = {
    "wafer": dict(label="regions on one wafer (stitched wires)", latency_ns=2.0, gbps=4096.0, pj_bit=0.15),
    "package": dict(label="dies in one package (die-to-die)", latency_ns=20.0, gbps=512.0, pj_bit=0.5),
    "board": dict(label="chips on one board (SerDes)", latency_ns=200.0, gbps=112.0, pj_bit=3.0),
    "cards": dict(label="cards in a server (PCIe/Ethernet class)", latency_ns=1500.0, gbps=50.0, pj_bit=10.0),
}

RETICLE_MM2 = 26 * 33           # largest exposure field; practical dies stay below it
ROM_ECC_FIXES = 0.6             # share of ROM-array defects that ECC corrects (assumption, see plan())

# KV cache in HBM next to each die (kv_mem="hbm"), for several long-context users. HBM3E 12-high:
# 36 GB, ~1.2 TB/s per stack (vendor figures); contract price ~$12-15/GB in 2026 (analyst figures;
# spot has traded far higher). PHY area per stack on the logic die, the most stacks one die's
# edge takes, read energy and the 2.5D (CoWoS-class) package per die are estimates.
HBM = dict(label="HBM3E 12-high", gb=36.0, tbps=1.2, efficiency=0.8, usd_per_gb=13.0, phy_mm2=12.0,
           max_stacks=6, pj_bit=4.0, idle_w=2.0, package_usd=900.0)

# Energy (pJ) and leakage, order-of-magnitude estimates. 130 nm ROM read from the bitline
# characterization (C*V^2 of a 256-row bitline); other values scaled from published 45 nm
# operation energies (Horowitz, ISSCC 2014) with conservative node factors. mac_* includes the
# local operand movement; OVERHEAD multiplies the dynamic energy for clock tree, control and wires.
ENERGY = {
    "ihp130": dict(mac8=1.0, mac4=0.5, mac2=0.25, rom_bit=0.10, sram_bit=0.50, leak_w_mm2=0.0003, d0=0.10),
    "n28": dict(mac8=0.25, mac4=0.12, mac2=0.06, rom_bit=0.030, sram_bit=0.10, leak_w_mm2=0.003, d0=0.05),
    "n7": dict(mac8=0.10, mac4=0.05, mac2=0.025, rom_bit=0.012, sram_bit=0.04, leak_w_mm2=0.006, d0=0.09),
    "n5": dict(mac8=0.08, mac4=0.04, mac2=0.020, rom_bit=0.010, sram_bit=0.035, leak_w_mm2=0.007, d0=0.10),
    "n3": dict(mac8=0.07, mac4=0.035, mac2=0.017, rom_bit=0.009, sram_bit=0.030, leak_w_mm2=0.008, d0=0.10),
}
OVERHEAD = 2.0

# wafer-scale integration: regions are reticle fields joined by wires stitched across the scribe
# lines (as Cerebras does with TSMC), so neighbouring regions talk through on-wafer wires
WAFER = dict(diameter_mm=300.0, edge_exclusion_mm=3.0, field_w_mm=26.0, field_h_mm=33.0, stitch_margin_mm=0.5,
             region_io_mm2=1.0)


# ------------------------------------------------------------------ model shapes
@dataclass
class Shape:
    name: str
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int                    # dense FFN width
    vocab: int
    seq_len: int = 2048
    head_dim: Optional[int] = None
    tied: bool = True                  # embedding and classifier share weights
    # mixture of experts
    n_experts: int = 0
    top_k: int = 0
    n_shared: int = 0
    expert_dim: int = 0
    first_dense: int = 0               # leading layers with a dense FFN
    router: str = "softmax"            # "sigmoid": DeepSeek-V3 / Kimi K2 scores + bias
    norm_topk: bool = True
    n_group: int = 1                   # group-limited routing (DeepSeek-V3: 8 groups, best 4 compete)
    topk_group: int = 1
    # multi-head latent attention (DeepSeek-V3 / Kimi K2)
    q_lora: int = 0
    kv_lora: int = 0
    rope_dim: int = 0
    nope_dim: int = 0
    v_dim: int = 0
    # sliding-window attention: per-layer window in positions (0 or missing = full attention)
    layer_windows: tuple = ()

    def window(self, layer):
        w = self.layer_windows[layer] if layer < len(self.layer_windows) else 0
        return min(w, self.seq_len) if w else self.seq_len

    @property
    def hd(self):
        return self.head_dim or self.dim // self.n_heads

    @property
    def mla(self):
        return self.kv_lora > 0

    def is_moe(self, layer):
        return self.n_experts > 0 and layer >= self.first_dense


PRESETS: Dict[str, Shape] = {
    "stories260K": Shape("stories260K", 64, 5, 8, 4, 172, 512, 512),
    "stories15M": Shape("stories15M", 288, 6, 6, 6, 768, 32000, 256),
    "stories110M": Shape("stories110M", 768, 12, 12, 12, 2048, 32000, 1024),
    "llama-3.2-1b": Shape("llama-3.2-1b", 2048, 16, 32, 8, 8192, 128256, 2048, head_dim=64),
    "llama-3.2-3b": Shape("llama-3.2-3b", 3072, 28, 24, 8, 8192, 128256, 2048, head_dim=128),
    "llama-3.1-8b": Shape("llama-3.1-8b", 4096, 32, 32, 8, 14336, 128256, 2048, tied=False),
    "llama-3.1-70b": Shape("llama-3.1-70b", 8192, 80, 64, 8, 28672, 128256, 2048, tied=False),
    "llama-3.1-405b": Shape("llama-3.1-405b", 16384, 126, 128, 8, 53248, 128256, 2048, tied=False),
    "mixtral-8x7b": Shape("mixtral-8x7b", 4096, 32, 32, 8, 14336, 32000, 2048, tied=False,
                          n_experts=8, top_k=2, expert_dim=14336),
    "deepseek-v3": Shape("deepseek-v3", 7168, 61, 128, 128, 18432, 129280, 4096, tied=False,
                         n_experts=256, top_k=8, n_shared=1, expert_dim=2048, first_dense=3,
                         router="sigmoid", n_group=8, topk_group=4,
                         q_lora=1536, kv_lora=512, rope_dim=64, nope_dim=128, v_dim=128),
    "kimi-k2": Shape("kimi-k2", 7168, 61, 64, 64, 18432, 163840, 4096, tied=False,
                     n_experts=384, top_k=8, n_shared=1, expert_dim=2048, first_dense=1, router="sigmoid",
                     q_lora=1536, kv_lora=512, rope_dim=64, nope_dim=128, v_dim=128),
}
PRESETS["llama-1B"] = Shape("llama-1B", 2048, 16, 32, 8, 8192, 128256, 2048)   # planner.PRESETS shape


def from_hf_config(path_or_dict, seq_len=None) -> Shape:
    """Hugging Face config.json -> Shape (Llama, Mistral, Qwen2/3, Mixtral, Qwen-MoE, DeepSeek-V3, Kimi K2)."""
    c = json.load(open(path_or_dict)) if isinstance(path_or_dict, str) else dict(path_or_dict)
    c = c.get("text_config", c)
    g = c.get
    dim = g("hidden_size")
    s = Shape(name=g("_name_or_path") or g("model_type", "model"), dim=dim, n_layers=g("num_hidden_layers"),
              n_heads=g("num_attention_heads"), n_kv_heads=g("num_key_value_heads") or g("num_attention_heads"),
              hidden_dim=g("intermediate_size"), vocab=g("vocab_size"),
              seq_len=seq_len or min(g("max_position_embeddings") or 2048, 4096),
              head_dim=g("head_dim"), tied=bool(g("tie_word_embeddings", False)))
    if g("n_routed_experts") or g("num_local_experts") or g("num_experts"):
        s.n_experts = g("n_routed_experts") or g("num_local_experts") or g("num_experts")
        s.top_k = g("num_experts_per_tok") or 2
        s.n_shared = g("n_shared_experts") or (1 if g("shared_expert_intermediate_size") else 0)
        s.expert_dim = g("moe_intermediate_size") or g("intermediate_size")
        s.first_dense = g("first_k_dense_replace") or 0
        if g("scoring_func") == "sigmoid" or g("topk_method") == "noaux_tc" or g("model_type") in ("deepseek_v3", "kimi_k2"):
            s.router = "sigmoid"
            s.norm_topk = bool(g("norm_topk_prob", True))
            s.n_group, s.topk_group = g("n_group") or 1, g("topk_group") or 1
    from .model import hf_layer_windows
    s.layer_windows = hf_layer_windows(c, s.n_layers)
    if g("kv_lora_rank"):
        s.q_lora, s.kv_lora = g("q_lora_rank") or 0, g("kv_lora_rank")
        s.rope_dim, s.nope_dim, s.v_dim = g("qk_rope_head_dim"), g("qk_nope_head_dim"), g("v_head_dim")
    return s


def from_llama2c(path, seq_len=None) -> Shape:
    """llama2.c .bin or hardwire .npz (dense or mixture of experts)"""
    import numpy as np
    from .model import load_model
    W = load_model(path)
    c = W.cfg
    return Shape(os.path.basename(path), c.dim, c.n_layers, c.n_heads, c.n_kv_heads, c.hidden_dim, c.vocab_size,
                 seq_len or c.seq_len, tied=bool(W.wcls is W.tok_emb or np.array_equal(W.wcls, W.tok_emb)), n_experts=c.n_experts,
                 top_k=c.top_k, n_shared=c.n_shared, expert_dim=c.expert_hidden if c.n_experts else 0,
                 first_dense=c.first_dense, router=c.router, norm_topk=c.norm_topk, n_group=c.n_group,
                 topk_group=c.topk_group, q_lora=c.q_lora, kv_lora=c.kv_lora,
                 rope_dim=c.rope_dim, nope_dim=c.nope_dim, v_dim=c.v_dim, layer_windows=tuple(c.layer_windows))


def load_shape(spec: str, seq_len=None) -> Shape:
    if spec in PRESETS:
        s = Shape(**asdict(PRESETS[spec]))
        if seq_len:
            s.seq_len = seq_len
        return s
    if spec.endswith(".json"):
        return from_hf_config(spec, seq_len)
    if spec.endswith(".bin") or spec.endswith(".npz") or os.path.exists(os.path.join(spec, "tok_emb.npy")):
        return from_llama2c(spec, seq_len)
    raise SystemExit(f"unknown model '{spec}': use a preset ({', '.join(PRESETS)}), a config.json or a llama2.c .bin")


# ------------------------------------------------------------------ blocks of work
# An op is (kind, a, b): "mv" rows x cols matvec, "norm" n, "vec" n, "kv" (n, 0, window),
# "attn" (heads, qk, v, window): a window W limits attention and the KV cache to the last W positions.
@dataclass
class Block:
    """A piece of the model that one die (or a group of dies) holds."""
    name: str
    layer: int
    weights: int                         # stored weights
    ops: List[tuple]                     # per-token work of this block (active part only)
    kv_values: int = 0                   # KV-cache values per token of context
    window: int = 0                      # attention window (positions kept in the KV cache; 0 = all)
    head: bool = False                   # embedding / classifier (stored at head_bits)
    part: str = ""                       # "experts 0-95" etc. when split


def _attn_ops(s: Shape, l: int):
    d, H, hd = s.dim, s.n_heads, s.hd
    if s.mla:
        # as the engine runs it (absorbed decode form): latent norms, per-head W_uk^T / q-rope / W_uv
        # matvecs, one shared key head of kv_lora + rope_dim values whose first kv_lora values are the values
        nd, rd, vd, C = s.nope_dim, s.rope_dim, s.v_dim, s.kv_lora
        src = s.q_lora or d
        ops, w = [("norm", d, 0)], 0
        if s.q_lora:
            ops += [("mv", s.q_lora, d), ("norm", s.q_lora, 0)]
            w += s.q_lora * d
        ops += [("mv", H * nd, src), ("mv", H * rd, src)] + [("mv", C, nd)] * H
        ops += [("mv", C + rd, d), ("norm", C, 0)] + [("vec", rd, 0)] * (H + 1)
        ops += [("kv", C + rd, 0, s.window(l)), ("attn", H, C + rd, C + rd, s.window(l))] + [("mv", vd, C)] * H + [("mv", d, H * vd)]
        kva = C + rd
        w += H * (nd + rd) * src + kva * d + H * (nd + vd) * C + d * H * vd
        return Block(f"L{l}.attn", l, w, ops, kv_values=kva, window=s.window(l))
    kv = s.n_kv_heads * hd
    ops = [("norm", d, 0), ("mv", H * hd, d), ("mv", kv, d), ("mv", kv, d), ("vec", H * hd, 0), ("vec", kv, 0),
           ("kv", kv, 0, s.window(l)), ("attn", H, hd, hd, s.window(l)), ("mv", d, H * hd)]
    w = H * hd * d * 2 + kv * d * 2
    return Block(f"L{l}.attn", l, w, ops, kv_values=2 * kv, window=s.window(l))


def _ffn_ops(hid, d):
    hidp = -(-hid // 8) * 8
    return [("mv", hid, d), ("mv", hid, d), ("vec", hidp, 0), ("mv", d, hidp)], 3 * hid * d


def blocks(s: Shape) -> List[Block]:
    d = s.dim
    out = [Block("embedding", -1, s.vocab * d, [("vec", d, 0)], head=True)]
    for l in range(s.n_layers):
        out.append(_attn_ops(s, l))
        if s.is_moe(l):
            ops, w1 = _ffn_ops(s.expert_dim, d)
            # as the engine runs it: shared experts, ROUTE (router matvec + top-k + gates), top-k experts
            route = ("route", s.n_experts, d, s.top_k, s.n_group, s.topk_group, int(s.router == "sigmoid"),
                     int(s.norm_topk))
            moe_ops = [("norm", d, 0)] + ops * s.n_shared + [route] + ops * s.top_k
            out.append(Block(f"L{l}.moe", l, s.n_experts * d + (s.n_experts + s.n_shared) * w1, moe_ops))
        else:
            ops, w1 = _ffn_ops(s.hidden_dim, d)
            out.append(Block(f"L{l}.ffn", l, w1, [("norm", d, 0)] + ops))
    if s.tied:   # one table serves the embedding lookup and the classifier: keep them on one die
        out.pop(0)
        out.append(Block("embedding+classifier", s.n_layers, s.vocab * d,
                         [("vec", d, 0), ("norm", d, 0), ("mv", s.vocab, d)], head=True))
    else:
        out.append(Block("classifier", s.n_layers, s.vocab * d, [("norm", d, 0), ("mv", s.vocab, d)], head=True))
    return out


def n_params(s: Shape):
    return sum(b.weights for b in blocks(s))


def active_params(s: Shape):
    tot = 0
    for b in blocks(s):
        tot += sum(o[1] * o[2] for o in b.ops if o[0] in ("mv", "route"))
    return min(tot, n_params(s))


# ------------------------------------------------------------------ per-die engine model
def _cyc_parts(ops, nb, rr, pos):
    """matvec + vector cycles (attention handled separately), same costs as planner.cycles_per_token."""
    vec = lambda n: -(-n // (8 * rr))
    t = 0
    for o in ops:
        k, a, b = o[0], o[1], o[2]
        if k == "mv":
            t += (-(-a // nb)) * vec(b) + 2
        elif k == "norm":
            t += 2 * vec(a) + 2
        elif k == "vec":
            t += vec(a) + 1
        elif k == "kv":
            t += a // 8 + 1
        elif k == "route":        # router matvec, [group scores], top-k (k scans of E logits, 8R per cycle), k gates, divide
            ng, tkg, sig, norm = (tuple(o[4:8]) + (1, 1, 0, 1)[len(o) - 4:]) if len(o) > 4 else (1, 1, 0, 1)
            t += (-(-a // nb)) * vec(b) + 2 + o[3] * vec(a) + vec(a) + o[3] + (32 if (norm or not sig) else 0)
            if ng > 1:
                t += ng * vec(a // ng) + tkg
    return t


def _attn_cycles(ops, ap, wpc, ppc, pos, rr=1):
    """attention cycles: same terms as planner.cycles_per_token (q load, scores, values, output)."""
    t = 0
    for o in ops:
        if o[0] != "attn":
            continue
        H, qk, v = o[1], o[2], o[3]
        n = min(pos + 1, o[4]) if len(o) > 4 and o[4] else pos + 1      # positions in the window
        apx = math.gcd(ap, H)
        npass = H // apx
        qw, vw = -(-qk // 8), -(-v // 8)
        t += npass * (-(-apx * qw // rr) + -(-n // ppc) * (-(-qw // wpc) + -(-vw // wpc)) + 32
                      + -(-apx * vw // rr)) + 1
    return t


def op_work(ops, pos, lane_bits, kv_bits, head=False):
    """per-token work of a list of ops: MACs, ROM bits read, KV bits read, vector element ops"""
    mac = rom = kv = vec = 0
    for o in ops:
        k = o[0]
        if k in ("mv", "route"):
            n = o[1] * o[2]
            mac += n
            rom += n * lane_bits
        elif k == "attn":
            H, qk, v = o[1], o[2], o[3]
            n = min(pos + 1, o[4]) if len(o) > 4 and o[4] else pos + 1
            mac += H * n * (qk + v)
        elif k == "kv":        # ("kv", values per position, 0, window): the cache read for one token
            n = min(pos + 1, o[3]) if len(o) > 3 and o[3] else pos + 1
            kv += o[1] * n * kv_bits
        elif k == "norm":
            vec += 2 * o[1]
        else:
            vec += o[1]
    return mac, rom, kv, vec


def die_cycles(ops, cfg, pos):
    """cycles for one token at position pos on a die running `ops` with engine config `cfg`."""
    return _cyc_parts(ops, cfg["banks"], cfg["rows"], pos) + \
        _attn_cycles(ops, cfg["heads"], cfg["wpc"], cfg["ppc"], pos, cfg["rows"]) + 3


def die_logic_um2_130(nb, rr, ap, wpc, ppc, wbits):
    lane = 2 if wbits <= 2 else 4 if wbits <= 4 else 8
    A = P.AREA
    bank = A.get("bank_rq", 70499) + A.get(f"lane{lane}", A["bank_unit"] - 70499) * (1 + (rr - 1) * 0.845)
    return A["core_fixed"] + nb * bank + (rr - 1) * A["vec_slice"] + ap * wpc * ppc * A["head_unit"]


@dataclass
class Die:
    index: int
    blocks: List[str]
    weights: int
    rom_bits: int
    kv_bits: int
    ops: List[tuple] = field(repr=False, default_factory=list)
    group: Optional[str] = None          # expert / tensor parallel group this die belongs to
    parts: List[tuple] = field(default_factory=list)   # (block name, None | ("experts" | "rows", lo, hi))
    group_size: int = 1
    config: Dict = field(default_factory=dict)
    area: Dict = field(default_factory=dict)
    cycles: float = 0.0
    hbm_stacks: int = 0                  # kv_mem="hbm": stacks next to this die
    kv_ext_bits: int = 0                 # kv_mem="hbm": KV-cache bits held in them (all users)


def _best_config(ops, logic_budget_um2_130, wbits, seq_len, heads, objective="balanced"):
    """Engine configuration for one die, within the logic budget (130 nm-equivalent um^2).

    fastest : fewest cycles per token
    balanced: smallest logic that reaches 80% of the fastest speed (default; past that point
              extra banks buy little)
    smallest: one bank, one head (minimum area)"""
    pos = seq_len // 2                                  # mean over the context
    has_attn = any(o[0] == "attn" for o in ops)
    qk = max([o[2] for o in ops if o[0] == "attn"] or [8])
    best = None
    feasible = []
    aps = [a for a in (1, 2, 4, 8, 16, 32, 64, 128) if a <= max(1, heads)] if has_attn else [1]
    wpcs = [w for w in (1, 2, 4, 8, 16, 32, 72) if w <= max(1, qk // 8)] if has_attn else [1]
    ppcs = (1, 2, 4, 8, 16, 32) if has_attn else (1,)
    for rr in (1, 2, 4, 8):
        attn = sorted({(ap, w, p): _attn_cycles(ops, ap, w, p, pos, rr) for ap in aps for w in wpcs for p in ppcs}.items(),
                      key=lambda kv: kv[0][0] * kv[0][1] * kv[0][2])
        nb = 1
        while nb <= 1 << 17:
            mv = _cyc_parts(ops, nb, rr, pos) + 3
            for (ap, w, p), ac in attn:
                a = die_logic_um2_130(nb, rr, ap, w, p, wbits)
                if a > logic_budget_um2_130:
                    continue
                c = mv + ac
                feasible.append((c, a, dict(banks=nb, rows=rr, heads=ap, wpc=w, ppc=p)))
            nb *= 2
    if not feasible:
        return None
    fastest = min(feasible, key=lambda x: (x[0], x[1]))
    if objective == "fastest":
        return fastest
    if objective == "smallest":
        return min(feasible, key=lambda x: (x[1], x[0]))
    ok = [x for x in feasible if x[0] <= fastest[0] / 0.8]
    return min(ok, key=lambda x: (x[1], x[0]))


@dataclass
class Plan:
    model: str
    node: str
    link: str
    wbits: int
    head_bits: int
    kv_bits: int
    context: int
    users: int
    max_die_mm2: float
    kv_mem: str
    params: int
    active_params: int
    dies: List[Die]
    totals: Dict
    notes: List[str]
    wafer: Optional[Dict] = None


def wafer_fields(diameter_mm=300.0, edge_mm=3.0, fw=26.0, fh=33.0):
    """reticle-field positions (centres, mm) that lie entirely inside the usable wafer circle,
    on the grid offset (centred or half-shifted) that fits the most fields"""
    r = diameter_mm / 2 - edge_mm
    best = []
    for ox in (0.0, fw / 2):
        for oy in (0.0, fh / 2):
            pts = []
            n = int(r // min(fw, fh)) + 2
            for i in range(-n, n + 1):
                for j in range(-n, n + 1):
                    cx, cy = i * fw + ox, j * fh + oy
                    corners = [(cx + sx * fw / 2, cy + sy * fh / 2) for sx in (-1, 1) for sy in (-1, 1)]
                    if all(x * x + y * y <= r * r for x, y in corners):
                        pts.append((cx, cy))
            if len(pts) > len(best):
                best = pts
    return best


def plan(shape: Shape, node="n5", wbits=4, head_bits=8, kv_bits=12, users=1, max_die_mm2=800.0,
         link="board", logic_fraction=0.25, clock_mhz=None, objective="balanced", wafer=False,
         defect_density=None, kv_mem="sram") -> Plan:
    """kv_mem: "sram" keeps every user's KV cache on the dies (the default); "hbm" keeps it in HBM
    stacks beside the dies that hold attention layers, which suits several long-context users"""
    N = dict(NODES[node])
    hbm = kv_mem == "hbm"
    if hbm and wafer:
        raise SystemExit("kv_mem='hbm' is for chips on boards/interposers, not wafer-scale")
    if wafer:
        link = "wafer"
        fw, fh, mg = WAFER["field_w_mm"], WAFER["field_h_mm"], WAFER["stitch_margin_mm"]
        max_die_mm2 = min(max_die_mm2, (fw - 2 * mg) * (fh - 2 * mg))
        N["io_mm2"] = WAFER["region_io_mm2"]
        N["rom"] = N["rom"] * 72 / 64            # SECDED ECC on every 64-bit ROM word
    L = LINKS[link]
    lane = 2 if wbits <= 2 else 4 if wbits <= 4 else 8
    clk = (clock_mhz or N["clock_mhz"]) * 1e6
    usable = max_die_mm2 - N["io_mm2"] - (HBM["max_stacks"] * HBM["phy_mm2"] if hbm else 0.0)
    mem_cap = usable * (1 - logic_fraction) * 1e6           # um^2 for ROM + KV per die
    notes = []

    def mem_um2(b: Block, frac=1.0):
        bits = b.weights * (head_bits if b.head else lane) * frac
        kv = b.kv_values * min(shape.seq_len, b.window or shape.seq_len) * kv_bits * users * frac
        return bits * N["rom"] + (0.0 if hbm else kv * N["sram"]), int(bits), int(kv)

    # ---- pack work items into dies, filling each die before opening the next.
    # A block that does not fit the space left is split: a mixture-of-experts layer into
    # groups of experts, anything else into groups of matrix rows. The pieces of one block
    # run in parallel on their dies (scatter the activation, gather the results).
    dies: List[Die] = []
    used: List[float] = []                    # um^2 of ROM + KV used on each die
    items = []                                # (die index, block name, ops, parallel-group id or None)

    def open_die():
        dies.append(Die(len(dies), [], 0, 0, 0))
        used.append(0.0)

    def place(di, name, ops, w, rb, kb, m, grp, part=None):
        d = dies[di]
        d.blocks.append(name)
        d.parts.append(part or (name, None))
        d.weights += w
        d.rom_bits += rb
        d.kv_bits += kb
        d.ops += ops
        used[di] += m
        items.append((di, name, ops, grp))

    open_die()
    for b in blocks(shape):
        m, rb, kb = mem_um2(b)
        free = mem_cap - used[-1]
        if m <= free:
            place(len(dies) - 1, b.name, b.ops, b.weights, rb, kb, m, None)
            continue
        if m <= mem_cap and not b.name.endswith(".moe"):
            open_die()
            place(len(dies) - 1, b.name, b.ops, b.weights, rb, kb, m, None)
            continue
        # split across the space left on this die plus as many new dies as needed
        moe = b.name.endswith(".moe")
        mvs = [o[1] for o in b.ops if o[0] == "mv"]
        units = shape.n_experts if moe else max(mvs) if mvs else shape.vocab if b.head else 1
        per_unit = m / units
        grp = b.name
        left, start, nparts = units, 0, 0
        while left > 0:
            free = mem_cap - used[-1]
            n_fit = int(free // per_unit)
            if n_fit < max(1, units // 64) and used[-1] > 0:      # too little room: next die
                open_die()
                continue
            n = max(1, min(left, n_fit))
            f = n / units
            if moe:
                eh, act = shape.expert_dim, shape.top_k + shape.n_shared
                share = max(1, round(act * f)) if n < units else act   # balanced routing
                ffn, _ = _ffn_ops(eh, shape.dim)
                ops = [("norm", shape.dim, 0), ("route", n, shape.dim, share)] + ffn * share
                label = f"{b.name} experts {start}-{start + n - 1}"
            else:
                ops = [(o[0], -(-o[1] * n // units) if o[0] == "mv" else o[1], o[2]) + tuple(o[3:]) for o in b.ops]
                label = f"{b.name} rows {start}-{start + n - 1}"
            place(len(dies) - 1, label, ops, int(b.weights * f), int(rb * f), int(kb * f), per_unit * n, grp,
                  (b.name, ("experts" if moe else "rows", start, start + n)))
            left -= n
            start += n
            nparts += 1
            if left > 0:
                open_die()
        if moe:
            notes.append(f"{b.name}: {shape.n_experts} experts over {nparts} dies; balanced routing assumed")
    if len(notes) > 4:
        moe_notes = [n_ for n_ in notes if "experts over" in n_]
        notes = [n_ for n_ in notes if "experts over" not in n_]
        notes.append(f"{len(moe_notes)} mixture-of-experts layers split across dies (e.g. {moe_notes[0]})")
    if hbm:
        for d in dies:
            d.kv_ext_bits, d.kv_bits = d.kv_bits, 0
    # ---- size each die's engine for all the work it holds, then area
    cache = {}
    for d in dies:
        rom_um2 = d.rom_bits * N["rom"]
        kv_um2 = d.kv_bits * N["sram"]
        budget_um2 = max(usable * 1e6 - rom_um2 - kv_um2, 0.0)
        key = (tuple(d.ops), round(budget_um2, -4))
        if key not in cache:
            cache[key] = _best_config(d.ops, budget_um2 / N["logic"], wbits, shape.seq_len, shape.n_heads, objective)
        best = cache[key]
        if best is None:
            raise SystemExit(f"die {d.index}: no engine fits; raise --max-die or --logic-fraction")
        cyc, logic130, cfg = best
        d.config = cfg
        d.cycles = cyc                                       # busy cycles per token (all its items)
        logic = logic130 * N["logic"]
        d.area = dict(rom_mm2=rom_um2 / 1e6, kv_mm2=kv_um2 / 1e6, logic_mm2=logic / 1e6, io_mm2=N["io_mm2"],
                      total_mm2=(rom_um2 + kv_um2 + logic) / 1e6 + N["io_mm2"])
    # ---- HBM: stacks per die for capacity, and for bandwidth so that reading one user's cache
    # takes no longer than the die's compute for that token
    hbm_wait = {}
    if hbm:
        pos_m = shape.seq_len // 2
        bw = HBM["tbps"] * 1e12 * HBM["efficiency"]
        for d in dies:
            if not d.kv_ext_bits:
                continue
            read_b = d.kv_ext_bits / users * (pos_m / shape.seq_len) / 8      # one user's token, mean position
            t_c = d.cycles / clk
            n_cap = math.ceil(d.kv_ext_bits / 8 / (HBM["gb"] * 1e9))
            n_bw = math.ceil(read_b / (bw * t_c)) if t_c > 0 else 1
            d.hbm_stacks = max(1, n_cap, min(n_bw, HBM["max_stacks"]))
            if d.hbm_stacks > HBM["max_stacks"]:
                notes.append(f"die {d.index}: its KV cache needs {d.hbm_stacks} HBM stacks, more than the "
                             f"{HBM['max_stacks']} one die takes; spread these layers over more dies")
            hbm_wait[d.index] = max(0.0, read_b / (bw * d.hbm_stacks) - t_c)
            d.area["phy_mm2"] = d.hbm_stacks * HBM["phy_mm2"]
            d.area["total_mm2"] += d.area["phy_mm2"]
    # ---- wafer: every region is exposed from the same base reticle, so all regions share one
    # engine configuration and one footprint; only the weight via layer differs per region
    if wafer:
        min_free = min(usable * 1e6 - d.rom_bits * N["rom"] - d.kv_bits * N["sram"] for d in dies)
        heavy = max(dies, key=lambda d: d.cycles)
        best = _best_config(heavy.ops, max(min_free, 0) / N["logic"], wbits, shape.seq_len, shape.n_heads, objective)
        if best is None:
            raise SystemExit("no common engine fits every region; raise --logic-fraction")
        _, logic130, cfg = best
        logic = logic130 * N["logic"]
        for d in dies:
            d.config = cfg
            d.cycles = die_cycles(d.ops, cfg, shape.seq_len // 2)
            d.area["logic_mm2"] = logic / 1e6
        foot = max(d.area["rom_mm2"] + d.area["kv_mm2"] for d in dies) + logic / 1e6 + N["io_mm2"]
        for d in dies:
            d.area["total_mm2"] = foot                     # same footprint in every field

    # ---- one token through the system
    act_bits = shape.dim * 20
    hop_s = L["latency_ns"] * 1e-9 + act_bits / (L["gbps"] * 1e9)
    pos = shape.seq_len // 2
    t, hops, at = 0.0, 0, items[0][0]
    k = 0
    while k < len(items):
        di, name, ops, grp = items[k]
        if grp is None:
            if di != at:
                hops += 1
                at = di
            t += (die_cycles(ops, dies[di].config, pos) - 3) / clk
            k += 1
            continue
        g = [it for it in items[k:] if it[3] == grp]
        span = {it[0] for it in g}
        if len(span) > 1 or at not in span:
            hops += 2                                        # scatter + gather
        t += max(die_cycles(it[2], dies[it[0]].config, pos) - 3 for it in g) / clk
        at = g[-1][0] if at not in span else at
        k += len(g)
    if shape.tied and len(dies) > 1:
        hops += 1                                            # embedding row travels from the last die to the first
    t_compute = t + sum(hbm_wait.values())                    # waiting for HBM counts as the die's time
    t_token = t_compute + hops * hop_s
    t_stage = max(d.cycles / clk + hbm_wait.get(d.index, 0.0) for d in dies) + (2 * hop_s if len(dies) > 1 else 0)
    n = len(dies)
    tot_area = sum(d.area["total_mm2"] for d in dies)
    totals = dict(
        dies=n, pipeline_stages=n, silicon_mm2=tot_area,
        largest_die_mm2=max(d.area["total_mm2"] for d in dies),
        rom_mm2=sum(d.area["rom_mm2"] for d in dies), kv_mm2=sum(d.area["kv_mm2"] for d in dies),
        logic_mm2=sum(d.area["logic_mm2"] for d in dies), io_mm2=sum(d.area["io_mm2"] for d in dies),
        weight_bits=sum(d.rom_bits for d in dies), kv_bits=sum(d.kv_bits for d in dies),
        tokens_per_s_one_user=1.0 / t_token,
        pipeline_limit_tokens_per_s=1.0 / t_stage,
        latency_ms_per_token=t_token * 1e3, compute_share=t_compute / t_token,
        link_bits_per_token=act_bits * hops, link_hops_per_token=hops, clock_mhz=clk / 1e6,
        distinct_engine_configs=len({json.dumps(d.config, sort_keys=True) for d in dies}),
    )
    totals["tokens_per_s_all_users"] = min(users * totals["tokens_per_s_one_user"], totals["pipeline_limit_tokens_per_s"])
    # ---- energy per token and power (estimates; see ENERGY)
    E = ENERGY[node]
    emac = E[f"mac{lane}"]
    mac = rom = kvb = vec = 0
    for d in dies:
        m_, r_, k_, v_ = op_work(d.ops, pos, lane, kv_bits)
        mac, rom, kvb, vec = mac + m_, rom + r_, kvb + k_, vec + v_
    e_pj = OVERHEAD * (mac * emac + rom * E["rom_bit"] * (72 / 64 if wafer else 1)
                       + (0 if hbm else kvb * E["sram_bit"]) + vec * E["mac8"]) + totals["link_bits_per_token"] * L["pj_bit"]
    if hbm:
        e_pj += kvb * HBM["pj_bit"]                             # the cache read comes from HBM
    leak_w = tot_area * E["leak_w_mm2"]
    # ---- per-die yield (Poisson), plain and with SECDED ECC on the weight ROM (hardwire.rom,
    # ecc=True: +8 check bits per 64, one bad bit per code word corrected). Assumed: 60% of the
    # defects that land in a ROM array hit a single cell or one bitline (one bit per code word:
    # corrected); the rest (wordlines, decoders) still kill the die until spare rows exist.
    if not wafer:
        d0 = defect_density if defect_density is not None else E["d0"]
        ys, ye = [], []
        for d in dies:
            a, r_ = d.area["total_mm2"], d.area["rom_mm2"]
            ys.append(math.exp(-d0 * a / 100))
            ye.append(math.exp(-d0 * (a + r_ * 0.125 - ROM_ECC_FIXES * r_ * 1.125) / 100))
        totals.update(defect_density_per_cm2=d0, die_yield=sum(ys) / len(ys), die_yield_rom_ecc=sum(ye) / len(ye),
                      rom_ecc_extra_mm2=0.125 * totals["rom_mm2"])
    if hbm:
        stacks = sum(d.hbm_stacks for d in dies)
        leak_w += stacks * HBM["idle_w"]
        totals.update(kv_mem="hbm", hbm_stacks=stacks, hbm_gb=stacks * HBM["gb"],
                      hbm_kv_gb=sum(d.kv_ext_bits for d in dies) / 8e9, hbm_dies=sum(1 for d in dies if d.hbm_stacks),
                      hbm_usd=stacks * HBM["gb"] * HBM["usd_per_gb"],
                      interposer_packages_usd=sum(1 for d in dies if d.hbm_stacks) * HBM["package_usd"],
                      tokens_per_s_per_user=1.0 / t_token)
    totals.update(energy_mj_per_token=e_pj * 1e-9, leakage_w=leak_w,
                  power_w_one_user=e_pj * 1e-12 * totals["tokens_per_s_one_user"] + leak_w,
                  power_w_busy=e_pj * 1e-12 * totals["pipeline_limit_tokens_per_s"] + leak_w)
    wafer_info = None
    if wafer:
        fields = wafer_fields(WAFER["diameter_mm"], WAFER["edge_exclusion_mm"], WAFER["field_w_mm"], WAFER["field_h_mm"])
        d0 = defect_density if defect_density is not None else E["d0"]
        region_cm2 = dies[0].area["total_mm2"] / 100
        defects = d0 * region_cm2 * n
        # killers: (a) the 1% of each region with no redundancy (sequencer, link control - triplicated
        # would make this negligible; counted here untriplicated), (b) two defects in the same
        # ECC group of 72 ROM sub-arrays (one bit of every codeword per sub-array)
        unprot_cm2 = 0.01 * region_cm2 * n
        rom_cm2 = sum(d.area["rom_mm2"] for d in dies) / 100
        group_cm2 = 72 * 0.03 / 100                       # 72 sub-arrays of ~0.03 mm2 (256 x 128 bits)
        groups = rom_cm2 / group_cm2
        lam_g = d0 * group_cm2
        p_double = 1 - math.exp(-lam_g) * (1 + lam_g)
        killers = d0 * unprot_cm2 + groups * p_double
        wafer_info = dict(
            fields_on_wafer=len(fields), regions_used=n, fits=n <= len(fields),
            wafers_needed=math.ceil(n / len(fields)), field_mm=(WAFER["field_w_mm"], WAFER["field_h_mm"]),
            region_mm2=dies[0].area["total_mm2"], used_mm2=n * dies[0].area["total_mm2"],
            defect_density_per_cm2=d0, expected_defects=defects, expected_killer_defects=killers,
            yield_estimate=math.exp(-killers), rom_ecc="SECDED (72,64), each codeword spread over 72 sub-arrays",
            spares="1 spare MAC per 16 banks, 1 spare attention unit per region, SRAM row/column repair",
            reticles_base=1, reticles_weights=n,
            layout=[dict(region=i, x_mm=fields[i][0], y_mm=fields[i][1]) for i in range(min(n, len(fields)))])
        order = sorted(range(len(fields)), key=lambda k: (round(fields[k][1], 3),
                       fields[k][0] if int(round((fields[k][1] - min(f[1] for f in fields)) / WAFER["field_h_mm"])) % 2 == 0
                       else -fields[k][0]))
        wafer_info["layout"] = [dict(region=i, x_mm=fields[order[i]][0], y_mm=fields[order[i]][1])
                                for i in range(min(n, len(fields)))]
    if users > 1:
        notes.append(f"KV cache sized for {users} concurrent users ({users}x context storage)")
    if not N["measured"]:
        notes.append(f"{N['label']}: densities and clock are estimates (see NODES in multichip.py)")
    if shape.n_experts and len(dies) > 1:
        notes.append("mixture-of-experts layers split across dies assume balanced routing; on one die the "
                     "cycle model is exact for the generated engine")
    if hbm:
        notes.append(f"KV cache in {HBM['label']} beside the dies ({HBM['gb']:.0f} GB, {HBM['tbps']} TB/s per stack, "
                     f"{HBM['phy_mm2']:.0f} mm² PHY each on the die; PHY area, energy and package cost are estimates)")
    return Plan(shape.name, node, link, wbits, head_bits, kv_bits, shape.seq_len, users, max_die_mm2, kv_mem,
                n_params(shape), active_params(shape), dies, totals, notes, wafer_info)


# ------------------------------------------------------------------ report
def _fmt_n(x):
    for u, s in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if x >= u:
            return f"{x / u:.2f}{s}"
    return str(x)


def _tps(x):
    return f"{x:,.0f}" if x >= 10 else f"{x:.2f}"


def report_md(p: Plan) -> str:
    t = p.totals
    N = NODES[p.node]
    L = LINKS[p.link]
    lines = [f"# {'Wafer' if p.wafer else 'Chip'} plan: {p.model}", "",
             f"- Model: {_fmt_n(p.params)} parameters ({_fmt_n(p.active_params)} used per token)",
             f"- Process: {N['label']}, {t['clock_mhz']:.0f} MHz; dies at most {p.max_die_mm2:.0f} mm²",
             f"- Weights: {p.wbits}-bit ({'ternary' if p.wbits <= 2 else 'int' + str(p.wbits)}), "
             f"embedding/classifier {p.head_bits}-bit; KV cache {p.kv_bits}-bit, context {p.context}, "
             f"{p.users} user(s)",
             f"- Links: {L['label']} ({L['latency_ns']:.0f} ns, {L['gbps']:.0f} Gbit/s per hop)", "",
             "## Result", "",
             f"| | |", "|---|---|",
             f"| {'Regions on the wafer' if p.wafer else 'Dies'} | **{t['dies']}** |",
             f"| Total silicon | {t['silicon_mm2']:,.0f} mm² (largest {'region' if p.wafer else 'die'} {t['largest_die_mm2']:.0f} mm²) |",
             f"| Area split | weights ROM {t['rom_mm2']:,.0f} mm² · KV cache {t['kv_mm2']:,.0f} mm² · "
             f"logic {t['logic_mm2']:,.0f} mm² · I/O {t['io_mm2']:,.0f} mm² |",
             f"| Speed, one user | **{_tps(t['tokens_per_s_one_user'])} tokens/s** "
             f"({t['latency_ms_per_token']:.3f} ms per token, {100 * t['compute_share']:.0f}% compute, rest links) |",
             f"| Total with {p.users} user(s) | {_tps(t['tokens_per_s_all_users'])} tokens/s "
             f"(ceiling {_tps(t['pipeline_limit_tokens_per_s'])} tokens/s when every die is busy with a "
             f"different user; each user needs its own KV cache, set with --users) |",
             f"| Data between dies | {t['link_bits_per_token'] / 8 / 1024:,.1f} KiB per token |",
             *([f"| Good dies (estimate) | {100 * t['die_yield']:.0f}% at {t['defect_density_per_cm2']:.2f} defects/cm²; "
                f"{100 * t['die_yield_rom_ecc']:.0f}% with ECC on the weight ROM (+{t['rom_ecc_extra_mm2']:,.0f} mm² in all) |"]
               if "die_yield" in t else []),
             *([f"| KV cache in HBM | **{t['hbm_stacks']} stacks** on {t['hbm_dies']} dies, {t['hbm_gb']:,.0f} GB "
                f"({t['hbm_kv_gb']:,.0f} GB of cache for {p.users} user(s)); HBM ~${t['hbm_usd'] / 1e3:,.0f}k + "
                f"2.5D packages ~${t['interposer_packages_usd'] / 1e3:,.0f}k per system (estimates) |"]
               if t.get("kv_mem") == "hbm" else []),
             f"| Different engine layouts | {t['distinct_engine_configs']} (dies with the same layout differ "
             f"only in their ROM via mask) |",
             f"| Power (estimate) | {t['power_w_one_user']:,.0f} W serving one user, {t['power_w_busy']:,.0f} W with every "
             f"die busy ({t['energy_mj_per_token']:.2f} mJ per token + {t['leakage_w']:,.0f} W leakage) |", ""]
    w = p.wafer
    if w:
        lines += ["## Wafer", "",
                  "| | |", "|---|---|",
                  f"| Fits on one {WAFER['diameter_mm']:.0f} mm wafer | **{'yes' if w['fits'] else 'no: ' + str(w['wafers_needed']) + ' wafers'}**: "
                  f"{w['regions_used']} of {w['fields_on_wafer']} reticle fields ({w['field_mm'][0]:.0f} × {w['field_mm'][1]:.0f} mm) used |",
                  f"| Region size | {w['region_mm2']:.0f} mm² each, identical base layout; {w['used_mm2']:,.0f} mm² in use |",
                  f"| Links | neighbouring regions joined by wires stitched across the scribe lines |",
                  f"| Defects | about {w['expected_defects']:.0f} per wafer at {w['defect_density_per_cm2']:.2f}/cm²; "
                  f"repaired by ROM ECC ({w['rom_ecc']}) and spares ({w['spares']}) |",
                  f"| Estimated good wafers | **{100 * w['yield_estimate']:.0f}%** ({w['expected_killer_defects']:.2f} unrepairable defects expected per wafer) |",
                  f"| Reticles | {w['reticles_base']} base reticle set stepped over every field + {w['reticles_weights']} "
                  f"weight-via reticles (one per region: each region holds different weights) |", ""]
    if p.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in p.notes] + [""]
    lines += ["## Dies", "", "| die | holds | weights | ROM mm² | KV mm² | logic mm² | total mm² | engine | cycles/token |",
              "|---|---|---|---|---|---|---|---|---|"]
    show = p.dies if len(p.dies) <= 40 else p.dies[:20] + p.dies[-10:]
    for d in show:
        held = ", ".join(d.blocks) if len(d.blocks) <= 3 else f"{d.blocks[0]} … {d.blocks[-1]} ({len(d.blocks)} blocks)"
        c = d.config
        eng = f"{c['banks']} banks × {8 * c['rows']} lanes, {c['heads']}×{c['wpc']}×{c['ppc']} attn"
        a = d.area
        lines.append(f"| {d.index} | {held} | {_fmt_n(d.weights)} | {a['rom_mm2']:.1f} | {a['kv_mm2']:.1f} | "
                     f"{a['logic_mm2']:.1f} | {a['total_mm2']:.1f} | {eng} | {d.cycles:,.0f} |")
        if len(p.dies) > 40 and d.index == 19:
            lines.append(f"| … | {len(p.dies) - 30} more dies | | | | | | | |")
    return "\n".join(lines) + "\n"


def wafer_svg(p: Plan) -> str:
    """map of the wafer: usable circle, reticle fields, region numbers in pipeline order"""
    w = p.wafer
    R = WAFER["diameter_mm"] / 2
    fw, fh = WAFER["field_w_mm"], WAFER["field_h_mm"]
    sc = 2.0
    size = 2 * R * sc + 40
    cx = cy = size / 2
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size:.0f}" height="{size:.0f}" '
           f'viewBox="0 0 {size:.0f} {size:.0f}" font-family="sans-serif">',
           f'<circle cx="{cx}" cy="{cy}" r="{R * sc}" fill="#F1EFE8" stroke="#5F5E5A"/>']
    used = {(round(r["x_mm"], 2), round(r["y_mm"], 2)): r["region"] for r in w["layout"]}
    for (x, y) in wafer_fields(WAFER["diameter_mm"], WAFER["edge_exclusion_mm"], fw, fh):
        k = used.get((round(x, 2), round(y, 2)))
        fill = "#CECBF6" if k is not None else "#FFFFFF"
        if k is not None and (k == 0 or k == p.totals["dies"] - 1):
            fill = "#F5C4B3"
        X, Y = cx + (x - fw / 2) * sc, cy + (y - fh / 2) * sc
        out.append(f'<rect x="{X:.1f}" y="{Y:.1f}" width="{fw * sc:.1f}" height="{fh * sc:.1f}" fill="{fill}" '
                   f'stroke="#888780" stroke-width="0.6"/>')
        if k is not None:
            out.append(f'<text x="{X + fw * sc / 2:.1f}" y="{Y + fh * sc / 2 + 5:.1f}" font-size="14" '
                       f'text-anchor="middle" fill="#26215C">{k}</text>')
    pts = " ".join(f"{cx + r['x_mm'] * sc:.1f},{cy + r['y_mm'] * sc:.1f}" for r in w["layout"])
    out.append(f'<polyline points="{pts}" fill="none" stroke="#D85A30" stroke-width="1.2" stroke-opacity="0.7"/>')
    out.append("</svg>")
    return "\n".join(out)


def to_json(p: Plan) -> dict:
    d = asdict(p)
    for x in d["dies"]:
        x.pop("ops", None)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire plan", description="Plan a hardwired LLM across one or more chips.")
    ap.add_argument("model", help="preset (" + ", ".join(PRESETS) + "), a Hugging Face config.json, or a llama2.c .bin")
    ap.add_argument("--node", default="n5", choices=list(NODES))
    ap.add_argument("--wbits", type=int, default=4, help="weight bits: 2 (ternary), 4 or 8")
    ap.add_argument("--head-bits", type=int, default=8, help="embedding / classifier bits")
    ap.add_argument("--kv-bits", type=int, default=12)
    ap.add_argument("--context", type=int, default=None, help="tokens of context held in the KV cache")
    ap.add_argument("--users", type=int, default=1, help="concurrent users (each needs its own KV cache)")
    ap.add_argument("--kv-mem", default="sram", choices=["sram", "hbm"],
                    help="where the KV cache lives: on the dies (sram) or in HBM stacks beside them (hbm)")
    ap.add_argument("--max-die", type=float, default=800.0, help="largest die in mm² (reticle ~858)")
    ap.add_argument("--link", default="board", choices=list(LINKS))
    ap.add_argument("--logic-fraction", type=float, default=0.25, help="share of each die kept for compute logic")
    ap.add_argument("--clock-mhz", type=float, default=None)
    ap.add_argument("--objective", default="balanced", choices=["balanced", "fastest", "smallest"],
                    help="engine size per die: balanced = smallest logic within 80%% of the fastest")
    ap.add_argument("--wafer", action="store_true", help="wafer-scale: all regions on one 300 mm wafer")
    ap.add_argument("--defect-density", type=float, default=None, help="defects per cm² for the yield estimate")
    ap.add_argument("-o", "--out", default=None, help="write plan.md and plan.json to this folder")
    ap.add_argument("--window", type=int, default=None,
                    help="what-if: sliding-window attention of this many positions (the model must be trained for it)")
    ap.add_argument("--global-every", type=int, default=0,
                    help="with --window: every k-th layer keeps full attention (Gemma 3: 6, gpt-oss: 2)")
    a = ap.parse_args(argv)
    s = load_shape(a.model, a.context)
    if a.window:
        k = a.global_every
        s.layer_windows = tuple(0 if k and (l + 1) % k == 0 else a.window for l in range(s.n_layers))
    p = plan(s, a.node, a.wbits, a.head_bits, a.kv_bits, a.users, a.max_die, a.link, a.logic_fraction, a.clock_mhz,
             a.objective, wafer=a.wafer, defect_density=a.defect_density, kv_mem=a.kv_mem)
    md = report_md(p)
    print(md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "plan.md"), "w").write(md)
        json.dump(to_json(p), open(os.path.join(a.out, "plan.json"), "w"), indent=1, default=float)
        if p.wafer:
            open(os.path.join(a.out, "wafer.svg"), "w").write(wafer_svg(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
