"""Compile an IntLlama into the engine's ROM images + micro-program.

The engine executes one instruction per macro-operation; a token takes
~3 + 12 * n_layers instructions.  All weights, tables and the program are
read-only (mask-ROM in silicon); only activations and the KV cache are RAM.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .intmodel import IntLlama

P_LANES = 8

OP = dict(EMBED=1, NORM=2, MATVEC=3, ROPE=4, KVSTORE=5, ATTN=6, SILU=7, END=8, ROUTE=9)
MODE = dict(ACT=0, RESADD=1, LOGITS=2, GRES=3, ASRC=1)
# NORM with mode ASRC normalizes the activation vector at a (length n) instead of the residual:
# 1/n is M (Q16), eps is w (latent norms of multi-head latent attention)
# MATVEC with l = j + 1 reads expert sel[j]: weights at w + sel[j] * c * cw, requant at rq + sel[j] * c
# (c = row groups per expert matrix). GRES adds the result to the residual scaled by gate j.

# instruction fields: name -> width (packed LSB first in this order)
FIELDS = [("op", 4), ("a", 16), ("b", 16), ("c", 16), ("w", 32), ("rq", 24), ("n", 16), ("cw", 12),
          ("mode", 2), ("l", 8), ("M", 17), ("S", 7), ("lut", 16)]
IW = sum(w for _, w in FIELDS)


def pack(**kw) -> int:
    word, off = 0, 0
    for name, w in FIELDS:
        v = int(kw.get(name, 0))
        assert 0 <= v < (1 << w), (name, v)
        word |= v << off
        off += w
    return word


@dataclass
class Images:
    params: Dict
    prog: List[int]
    prog_text: List[str]
    wrom: List[int]            # NB x 8 x WBL bits: bank b holds rows b, b+NB, ... (transformer weights)
    rq: List[int]              # NB x {S(7), M(17)} per row group
    nc: List[int]              # norm constants (16-bit two's complement)
    silu: List[int]            # 16-bit two's complement
    rsq: List[int]
    exp2: List[int]
    cos: List[int]
    sin: List[int]
    stats: Dict = field(default_factory=dict)
    crom: List[int] = field(default_factory=list)   # NB x 64 bits: int8 embedding / classifier rows
    rbias: List[int] = field(default_factory=list)  # router selection bias, Q15 (sigmoid routers)


def compile_llm(q: IntLlama, nb: int = 1, ap: int = 1, wpc: int = 1, ppc: int = 1, rr: int = 1) -> Images:
    """nb: weight-ROM banks (rows computed in parallel); ap: attention heads in parallel;
    wpc: 8-value words per head per cycle in attention (divides head_size / 8);
    ppc: past positions per cycle in attention (KV cache banked by position);
    rr: activation rows (8 values each) per cycle: lanes per bank and vector width = 8 * rr."""
    c, p = q.c, q.p
    mla = c.mla
    # attention as the engine sees it. MLA: one shared key/value head of kv_lora + rope_dim values
    HSK = c.kv_lora + c.rope_dim if mla else c.head_size
    KVD = HSK if mla else c.kv_dim
    if mla:
        for nm in ("kv_lora", "rope_dim", "nope_dim", "v_dim") + (("q_lora",) if c.q_lora else ()):
            assert getattr(c, nm) % P_LANES == 0, f"{nm} must be a multiple of 8"
    assert HSK % P_LANES == 0, "head size must be a multiple of 8"
    assert c.n_heads % ap == 0, "heads in parallel must divide the number of heads"
    assert KVD % P_LANES == 0
    assert (HSK // P_LANES) % wpc == 0, "words per cycle must divide head_size / 8"
    assert c.seq_len % ppc == 0, "positions per cycle must divide the context length"
    AB = p.AB
    # transformer weights are packed in WBL-bit lanes (ternary: 2, int3/int4: 4, else 8);
    # embedding / classifier rows stay int8 in their own ROM
    WBL = 2 if p.WB <= 2 else (4 if p.WB <= 4 else 8)
    wrom, crom, rq, nc, silu, prog, txt, rbias = [], [], [], [], [], [], [], []

    def rq_entry(m, s_):
        return ((int(s_) & 0x7F) << 17) | (int(m) & 0x1FFFF)

    def add_matrix(Wq, M, S, rom=None, lb=None):
        rom = wrom if rom is None else rom
        lb = WBL if lb is None else lb
        lo, hi = -(1 << (lb - 1)), (1 << (lb - 1)) - 1
        assert Wq.min() >= lo and Wq.max() <= hi, f"weights do not fit {lb}-bit lanes"
        rows, cols = Wq.shape
        cw = -(-cols // (P_LANES * rr))           # word groups: rr words of 8 per bank per cycle
        groups = -(-rows // nb)
        base, rqb = len(rom), len(rq)
        Wp = np.zeros((groups * nb, cw * P_LANES * rr), np.int64)
        Wp[:rows, :cols] = Wq
        Mp = np.zeros(groups * nb, np.int64)
        Sp = np.zeros(groups * nb, np.int64)
        Mp[:rows], Sp[:rows] = M, S
        for g in range(groups):
            for w in range(cw):
                word = 0
                for b in range(nb):
                    r = g * nb + b
                    for j in range(rr):
                        for k in range(P_LANES):
                            word |= (int(Wp[r, (w * rr + j) * P_LANES + k]) & ((1 << lb) - 1)) \
                                << (8 * lb * (b * rr + j) + lb * k)
                rom.append(word)
            rqw = 0
            for b in range(nb):
                rqw |= rq_entry(Mp[g * nb + b], Sp[g * nb + b]) << (24 * b)
            rq.append(rqw)
        return base, rqb, cw

    def add_norm(n):
        b = len(nc)
        nc.extend(int(v) & 0xFFFF for v in n["C"])
        return b

    # activation scratch layout (element addresses)
    dim, kv = c.dim, KVD
    hid = max(c.hidden_dim if not all(c.is_moe(l) for l in range(c.n_layers)) else 0,
              c.expert_hidden if c.moe else 0)        # widest FFN of any layer (scratch size)
    hidp = -(-hid // P_LANES) * P_LANES
    lay = {}
    a = 0
    if mla:
        H = c.n_heads
        regions = (("xb", dim), ("cq", c.q_lora), ("qn", H * c.nope_dim), ("q", H * HSK), ("k", HSK),
                   ("att", H * HSK), ("vo", H * c.v_dim), ("xb2", dim), ("h1", hidp), ("h3", hidp), ("hb", hidp),
                   ("xf", dim))
    else:
        regions = (("xb", dim), ("q", dim), ("k", kv), ("v", kv), ("att", dim), ("xb2", dim),
                   ("h1", hidp), ("h3", hidp), ("hb", hidp), ("xf", dim))
    for name, size in regions:
        lay[name] = a
        a += -(-size // P_LANES) * P_LANES
    if mla:
        lay["v"] = lay["k"]                       # values are read from the keys
    n_act = a

    # classifier / embedding (int8 rows; one shared table when the model ties them)
    wcls_base, wcls_rq, wcls_cw = add_matrix(q.WCLS, q.ML, np.zeros(len(q.ML), np.int64), rom=crom, lb=8)
    tied = np.array_equal(q.EMB, q.WCLS)
    emb_base = wcls_base
    if not tied:              # separate embedding table, same layout (row r: group r // nb, bank r % nb)
        emb_base = len(crom)
        add_matrix(q.EMB, q.ME, q.SE, rom=crom, lb=8)
        del rq[-(-len(q.ME) // nb):]                     # the embedding's requant words follow below
    emb_rq = len(rq)
    V = len(q.ME)
    for g in range(-(-V // nb)):
        rqw = 0
        for b in range(nb):
            r = g * nb + b
            if r < V:
                rqw |= rq_entry(q.ME[r], q.SE[r]) << (24 * b)
        rq.append(rqw)

    def emit(t, **kw):
        prog.append(pack(**kw))
        txt.append(t)

    emit("EMBED", op=OP["EMBED"], w=emb_base, rq=emb_rq, n=dim, cw=wcls_cw)
    def mv(t, m, a, b, mode="ACT"):
        wb, rb, cw = add_matrix(m["W"], m["M"], m["S"])
        emit(t, op=OP["MATVEC"], a=a, b=b, w=wb, rq=rb, n=m["W"].shape[0], cw=cw, mode=MODE[mode])

    def act_norm(t, n, a, length):
        emit(t, op=OP["NORM"], a=a, b=a, c=add_norm(n), n=length, S=n["SC"], M=n["DM"], w=n["EPS"],
             mode=MODE["ASRC"])

    def mla_attention(l, L):
        H, nd, rd, vd, C = c.n_heads, c.nope_dim, c.rope_dim, c.v_dim, c.kv_lora
        src = lay["xb"]
        if c.q_lora:
            mv(f"L{l} MATVEC wq_a", L["wqa"], lay["xb"], lay["cq"])
            act_norm(f"L{l} NORM q latent", L["nq"], lay["cq"], c.q_lora)
            src = lay["cq"]
        mv(f"L{l} MATVEC wq_nope", L["wqn"], src, lay["qn"])
        for h in range(H):
            mv(f"L{l} MATVEC wq_rope h{h}", L["wqpe"][h], src, lay["q"] + h * HSK + C)
        for h in range(H):
            mv(f"L{l} MATVEC w_uk^T h{h}", L["wuk"][h], lay["qn"] + h * nd, lay["q"] + h * HSK)
        mv(f"L{l} MATVEC wkv_a", L["wkva"], lay["xb"], lay["k"])
        act_norm(f"L{l} NORM kv latent", L["nkv"], lay["k"], C)
        for h in range(H):
            emit(f"L{l} ROPE q h{h}", op=OP["ROPE"], a=lay["q"] + h * HSK + C, n=rd)
        emit(f"L{l} ROPE k", op=OP["ROPE"], a=lay["k"] + C, n=rd)
        emit(f"L{l} KVSTORE latent", op=OP["KVSTORE"], a=lay["k"], c=lay["k"], l=l)
        emit(f"L{l} ATTN (latent)", op=OP["ATTN"], a=lay["q"], b=lay["att"], l=l, M=L["MA"], S=L["SA"])
        for h in range(H):
            mv(f"L{l} MATVEC w_uv h{h}", L["wuv"][h], lay["att"] + h * HSK, lay["vo"] + h * vd)
        mv(f"L{l} MATVEC wo +=", L["wo"], lay["vo"], 0, "RESADD")

    for l, L in enumerate(q.layers):
        mats = {k: add_matrix(L[k]["W"], L[k]["M"], L[k]["S"]) for k in ("wq", "wk", "wv", "wo", "w1", "w3", "w2")
                if k in L and not (mla and k == "wo")}
        n1 = add_norm(L["n1"])
        if mla:
            emit(f"L{l} NORM att", op=OP["NORM"], b=lay["xb"], c=n1, n=dim, S=L["n1"]["SC"])
            mla_attention(l, L)
        n2 = add_norm(L["n2"])
        sb = len(silu)
        silu.extend(int(v) & 0xFFFF for v in L["SILU"])
        if not mla:
            emit(f"L{l} NORM att", op=OP["NORM"], b=lay["xb"], c=n1, n=dim, S=L["n1"]["SC"])
            for nm, dst, mode in (("wq", "q", "ACT"), ("wk", "k", "ACT"), ("wv", "v", "ACT")):
                wb, rb, cw = mats[nm]
                emit(f"L{l} MATVEC {nm}", op=OP["MATVEC"], a=lay["xb"], b=lay[dst], w=wb, rq=rb,
                     n=getattr(L[nm]["W"], "shape")[0], cw=cw, mode=MODE[mode])
            emit(f"L{l} ROPE q", op=OP["ROPE"], a=lay["q"], n=dim)
            emit(f"L{l} ROPE k", op=OP["ROPE"], a=lay["k"], n=kv)
            emit(f"L{l} KVSTORE", op=OP["KVSTORE"], a=lay["k"], c=lay["v"], l=l)
            emit(f"L{l} ATTN", op=OP["ATTN"], a=lay["q"], b=lay["att"], l=l, M=L["MA"], S=L["SA"])
            wb, rb, cw = mats["wo"]
            emit(f"L{l} MATVEC wo +=", op=OP["MATVEC"], a=lay["att"], w=wb, rq=rb, n=dim, cw=cw,
                 mode=MODE["RESADD"])
        emit(f"L{l} NORM ffn", op=OP["NORM"], b=lay["xb2"], c=n2, n=dim, S=L["n2"]["SC"])

        lh = c.expert_hidden if L["moe"] else c.hidden_dim       # this layer's FFN width

        def ffn(tag, E, slot=0, gated=False, bases=None):
            for nm, dst in (("w1", "h1"), ("w3", "h3")):
                wb, rb, cw, grp = bases[nm] if bases else (*mats_e[nm], 0)
                emit(f"L{l} MATVEC {nm}{tag}", op=OP["MATVEC"], a=lay["xb2"], b=lay[dst], w=wb, rq=rb, n=lh, cw=cw,
                     mode=MODE["ACT"], l=slot, c=grp)
            emit(f"L{l} SILU*{tag}", op=OP["SILU"], a=lay["h1"], c=lay["h3"], b=lay["hb"], n=lh, lut=sb,
                 M=L["MH"], S=L["SH"])
            wb, rb, cw, grp = bases["w2"] if bases else (*mats_e["w2"], 0)
            emit(f"L{l} MATVEC w2{tag} +=", op=OP["MATVEC"], a=lay["hb"], w=wb, rq=rb, n=dim, cw=cw,
                 mode=MODE["GRES" if gated else "RESADD"], l=slot, c=grp)

        if not L["moe"]:
            mats_e = mats
            ffn("", L)
            continue
        for si, E in enumerate(L["shared"]):
            mats_e = {k: add_matrix(E[k]["W"], E[k]["M"], E[k]["S"]) for k in ("w1", "w3", "w2")}
            ffn(f" shared{si}", E)
        rw, rrq, rcw = add_matrix(L["wr"]["W"], L["wr"]["M"], L["wr"]["S"])
        if c.router == "sigmoid":       # sigmoid table in the SiLU ROM, selection bias in the bias ROM
            sgb, rbb = len(silu), len(rbias)
            silu.extend(int(v) & 0xFFFF for v in L["SIG"])
            rbias.extend(int(v) & 0xFFFFFF for v in L["RB"])
            emit(f"L{l} ROUTE sigmoid top-{c.top_k} of {c.n_experts}", op=OP["ROUTE"], a=lay["xb2"], w=rw, rq=rrq,
                 n=c.n_experts, cw=rcw, lut=sgb, c=rbb)
        else:
            emit(f"L{l} ROUTE top-{c.top_k} of {c.n_experts}", op=OP["ROUTE"], a=lay["xb2"], w=rw, rq=rrq,
                 n=c.n_experts, cw=rcw, M=L["MG"], S=L["SG"])
        # all experts of one matrix back to back: expert e starts at base + e * groups * cw
        bases = {}
        for nm in ("w1", "w3", "w2"):
            first = None
            for e, E in enumerate(L["experts"]):
                wb, rb, cw = add_matrix(E[nm]["W"], E[nm]["M"], E[nm]["S"])
                grp = -(-E[nm]["W"].shape[0] // nb)
                if first is None:
                    first = (wb, rb, cw, grp)
                assert wb == first[0] + e * grp * cw and rb == first[1] + e * grp
            bases[nm] = first
        for j in range(c.top_k):
            ffn(f" expert slot {j}", None, slot=j + 1, gated=True, bases=bases)
    nf = add_norm(q.nf)
    emit("NORM final", op=OP["NORM"], b=lay["xf"], c=nf, n=dim, S=q.nf["SC"])
    emit("MATVEC wcls -> argmax", op=OP["MATVEC"], a=lay["xf"], w=wcls_base, rq=wcls_rq, n=c.vocab_size,
         cw=wcls_cw, mode=MODE["LOGITS"])
    emit("END", op=OP["END"])

    hs = HSK
    params = dict(AB=AB, XW=p.XW, FX=p.FX, RL=p.RL, MANT=p.MANT, NT=p.NT, ROPE_F=p.ROPE_F, UF=p.UF,
                  EXPF=p.EXPF, RECF=p.RECF, DIM=dim, KVD=kv, HID=hid, NL=c.n_layers, NH=c.n_heads,
                  NKVH=1 if mla else c.n_kv_heads, KVMUL=c.n_heads if mla else c.kv_mul, HS=hs, SEQ=c.seq_len, VOCAB=c.vocab_size,
                  DIVM=q.DIVM, DIVS=q.DIVS, EPS=q.EPS, SLSH=q.SLSH, AOFF=q.AOFF, N_ACT=n_act,
                  N_PROG=len(prog), N_W=len(wrom), N_RQ=len(rq), N_NC=(-(-len(nc) // 8) + rr) * 8, N_SILU=len(silu),
                  IW=IW, lay=lay, NB=nb, AP=ap, HW=hs // P_LANES, NPASS=c.n_heads // ap, KSL=kv // P_LANES, WPC=wpc, PPC=ppc, WBL=WBL, N_C=len(crom), R=rr,
                  NE=max(c.n_experts, 1), TOPK=max(c.top_k, 1), GF=p.GF, RHS=q.RHS, VFK=int(mla),
                  RSIG=int(c.router == "sigmoid"), RNORM=int(c.norm_topk), NGRP=max(c.n_group, 1),
                  TKG=max(c.topk_group, 1), N_RB=max(len(rbias), 1))
    if c.moe:
        assert c.n_experts % max(c.n_group, 1) == 0, "experts must split evenly into groups"
    rsq = [int(v) for v in q.RSQ]
    exp2 = [int(v) for v in q.EXP2]
    cos = [int(v) & 0xFFFF for v in q.COS.reshape(-1)]
    sin = [int(v) & 0xFFFF for v in q.SIN.reshape(-1)]
    stats = dict(weight_rom_bits=(len(wrom) * 8 * WBL + len(crom) * 64) * nb * rr, rq_rom_bits=len(rq) * 24 * nb, nc_bits=len(nc) * 16,
                 silu_bits=len(silu) * 16, rsq_bits=len(rsq) * 25, exp_bits=len(exp2) * 16,
                 rope_bits=2 * len(cos) * 16, prog_bits=len(prog) * IW,
                 kv_cache_bits=(1 if mla else 2) * c.n_layers * c.seq_len * kv * AB, act_bits=n_act * AB,
                 residual_bits=dim * p.XW, score_buf_bits=c.seq_len * 32)
    return Images(params, prog, txt, wrom, rq, nc, silu, rsq, exp2, cos, sin, stats, crom, rbias)


def write_images(im: Images, outdir: str):
    os.makedirs(outdir, exist_ok=True)

    def wr(name, vals, width):
        nd = (width + 3) // 4
        with open(os.path.join(outdir, name), "w") as f:
            f.writelines(f"{v:0{nd}x}\n" for v in vals)

    wr("prog.hex", im.prog, IW)
    wr("wrom.hex", im.wrom, 8 * im.params["WBL"] * im.params["NB"] * im.params["R"])
    wr("crom.hex", im.crom, 64 * im.params["NB"] * im.params["R"])
    wr("rq.hex", im.rq, 24 * im.params["NB"])
    nc = im.nc + [0] * (im.params["N_NC"] - len(im.nc))
    wr("nc.hex", [sum(nc[i + k] << (16 * k) for k in range(8)) for i in range(0, len(nc), 8)], 128)
    wr("silu.hex", im.silu, 16)
    wr("rb.hex", im.rbias or [0], 24)
    wr("rsq.hex", im.rsq, 25)
    wr("exp2.hex", im.exp2, 16)
    wr("cos.hex", [sum(im.cos[i + k] << (16 * k) for k in range(4)) for i in range(0, len(im.cos), 4)], 64)
    wr("sin.hex", [sum(im.sin[i + k] << (16 * k) for k in range(4)) for i in range(0, len(im.sin), 4)], 64)
    with open(os.path.join(outdir, "program.txt"), "w") as f:
        for i, t in enumerate(im.prog_text):
            f.write(f"{i:3d}: {t}\n")
