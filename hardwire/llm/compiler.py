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

OP = dict(EMBED=1, NORM=2, MATVEC=3, ROPE=4, KVSTORE=5, ATTN=6, SILU=7, END=8, ROUTE=9, XIN=10)
MODE = dict(ACT=0, RESADD=1, LOGITS=2, GRES=3, ASRC=1)
# NORM with mode ASRC normalizes the activation vector at a (length n) instead of the residual:
# 1/n is M (Q16), eps is w (latent norms of multi-head latent attention)
# MATVEC with l = j + 1 reads expert sel[j]: weights at w + sel[j] * c * cw, requant at rq + sel[j] * c
# (c = row groups per expert matrix). GRES adds the result to the residual scaled by gate j.

# instruction fields: name -> width (packed LSB first in this order)
FIELDS = [("op", 4), ("a", 16), ("b", 16), ("c", 16), ("w", 32), ("rq", 24), ("n", 16), ("cw", 12),
          ("mode", 3), ("l", 8), ("M", 17), ("S", 7), ("lut", 16), ("e", 16)]
# e: ROUTE: end of the expert range held by this die (0: all; start in b); MATVEC LOGITS: row offset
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


XIN_X, XIN_ACT, XIN_BEST = 1, 2, 4      # XIN: load the residual / an activation vector / the best logit


class _Shape:
    def __init__(self, shape):
        self.shape = shape


class _Count(list):
    """stands in for a ROM image when only the program is wanted (dry=True): counts words"""

    def __init__(self):
        super().__init__()
        self.n = 0

    def __len__(self):
        return self.n

    def append(self, v):
        self.n += 1

    def extend_n(self, k):
        self.n += k

    def __delitem__(self, sl):
        self.n -= len(range(*sl.indices(self.n)))


def compile_llm(q: IntLlama, nb: int = 1, ap: int = 1, wpc: int = 1, ppc: int = 1, rr: int = 1,
                items=None, dry: bool = False) -> Images:
    """nb: weight-ROM banks (rows computed in parallel); ap: attention heads in parallel;
    wpc: 8-value words per head per cycle in attention (divides head_size / 8);
    ppc: past positions per cycle in attention (KV cache banked by position);
    rr: activation rows (8 values each) per cycle: lanes per bank and vector width = 8 * rr.
    dry: only the program and the memory sizes (no ROM images): for emulating very large systems.
    items: the part of the model this die runs (multi-die systems, see hardwire.llm.system):
      ("embed",) or ("embed", lo, hi) (embedding rows lo..hi-1: other tokens pass x through), ("attn", l), ("ffn", l, lo, hi, first) (experts lo..hi-1 of an expert layer; first: the
      part that normalizes the input and runs the shared experts), ("head", lo, hi, first) (classifier rows)."""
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
    if dry:
        wrom, crom, rq = _Count(), _Count(), _Count()

    def rq_entry(m, s_):
        return ((int(s_) & 0x7F) << 17) | (int(m) & 0x1FFFF)

    def add_matrix(Wq, M, S, rom=None, lb=None):
        rom = wrom if rom is None else rom
        lb = WBL if lb is None else lb
        rows, cols = Wq.shape
        cw = -(-cols // (P_LANES * rr))           # word groups: rr words of 8 per bank per cycle
        groups = -(-rows // nb)
        base, rqb = len(rom), len(rq)
        if dry:
            rom.extend_n(groups * cw)
            rq.extend_n(groups)
            return base, rqb, cw
        lo, hi = -(1 << (lb - 1)), (1 << (lb - 1)) - 1
        assert Wq.min() >= lo and Wq.max() <= hi, f"weights do not fit {lb}-bit lanes"
        Wp = np.zeros((groups * nb, cw * P_LANES * rr), np.int64)
        Wp[:rows, :cols] = Wq
        Mp = np.zeros(groups * nb, np.int64)
        Sp = np.zeros(groups * nb, np.int64)
        Mp[:rows], Sp[:rows] = M, S
        # vectorized packing: word (g, w) holds, for bank b, row j, lane k, the value
        # Wp[g*nb + b, (w*rr + j)*8 + k] at bit offset lb * ((b*rr + j)*8 + k)
        A = Wp.reshape(groups, nb, cw, rr, P_LANES).transpose(0, 2, 1, 3, 4).reshape(groups * cw, -1)
        A = (A & ((1 << lb) - 1)).astype(np.uint8)
        per = 8 // lb
        A = A.reshape(len(A), -1, per)
        by = np.zeros(A.shape[:2], np.uint8)
        for i in range(per):
            by |= (A[:, :, i] << (lb * i)).astype(np.uint8)
        rom.extend(int.from_bytes(r.tobytes(), "little") for r in by)
        Mp_ = Mp.reshape(groups, nb).astype(np.uint64)
        e_ = ((Sp.reshape(groups, nb).astype(np.uint64) & 0x7F) << np.uint64(17)) | (Mp_ & np.uint64(0x1FFFF))
        for g in range(groups):
            rq.append(sum(int(e_[g, b_]) << (24 * b_) for b_ in range(nb)))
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

    def emit(t, **kw):
        prog.append(pack(**kw))
        txt.append(t)

    def rq_rows(M, S):
        base = len(rq)
        for g in range(-(-len(M) // nb)):
            rqw = 0
            for b_ in range(nb):
                r = g * nb + b_
                if r < len(M):
                    rqw |= rq_entry(M[r], S[r]) << (24 * b_)
            rq.append(rqw)
        return base

    def mv(t, m, a, b, mode="ACT"):
        wb, rb, cw = add_matrix(m["W"], m["M"], m["S"])
        emit(t, op=OP["MATVEC"], a=a, b=b, w=wb, rq=rb, n=m["W"].shape[0], cw=cw, mode=MODE[mode])

    def act_norm(t, n, a, length):
        emit(t, op=OP["NORM"], a=a, b=a, c=add_norm(n), n=length, S=n["SC"], M=n["DM"], w=n["EPS"],
             mode=MODE["ASRC"])

    kvl = {}                                     # model layer -> this die's KV-cache layer

    def mla_attention(l, L):
        H, nd, rd, vd, C = c.n_heads, c.nope_dim, c.rope_dim, c.v_dim, c.kv_lora
        src = lay["xb"]
        if c.q_lora:
            mv(f"L{l} MATVEC wq_a", L["wqa"], lay["xb"], lay["cq"])
            act_norm(f"L{l} NORM q latent", L["nq"], lay["cq"], c.q_lora)
            src = lay["cq"]
        mv(f"L{l} MATVEC wq_nope", L["wqn"], src, lay["qn"])
        # all heads' rotary query parts in one matrix; head h's rows land at q + h * HSK + C
        cat = {k_: np.concatenate([m[k_] for m in L["wqpe"]]) for k_ in ("W", "M", "S")}
        wb, rb, cw = add_matrix(cat["W"], cat["M"], cat["S"])
        emit(f"L{l} MATVEC wq_rope (all heads, strided)", op=OP["MATVEC"], a=src, b=lay["q"] + C, w=wb, rq=rb,
             n=H * rd, cw=cw, mode=MODE["ACT"], e=rd, c=HSK)
        for h in range(H):
            mv(f"L{l} MATVEC w_uk^T h{h}", L["wuk"][h], lay["qn"] + h * nd, lay["q"] + h * HSK)
        mv(f"L{l} MATVEC wkv_a", L["wkva"], lay["xb"], lay["k"])
        act_norm(f"L{l} NORM kv latent", L["nkv"], lay["k"], C)
        for h in range(H):
            emit(f"L{l} ROPE q h{h}", op=OP["ROPE"], a=lay["q"] + h * HSK + C, n=rd)
        emit(f"L{l} ROPE k", op=OP["ROPE"], a=lay["k"] + C, n=rd)
        emit(f"L{l} KVSTORE latent", op=OP["KVSTORE"], a=lay["k"], c=lay["k"], l=kvl[l])
        emit(f"L{l} ATTN (latent)", op=OP["ATTN"], a=lay["q"], b=lay["att"], l=kvl[l], M=L["MA"], S=L["SA"])
        for h in range(H):
            mv(f"L{l} MATVEC w_uv h{h}", L["wuv"][h], lay["att"] + h * HSK, lay["vo"] + h * vd)
        mv(f"L{l} MATVEC wo +=", L["wo"], lay["vo"], 0, "RESADD")

    def attention(l, L):
        emit(f"L{l} NORM att", op=OP["NORM"], b=lay["xb"], c=add_norm(L["n1"]), n=dim, S=L["n1"]["SC"])
        if mla:
            mla_attention(l, L)
            return
        for nm, dst in (("wq", "q"), ("wk", "k"), ("wv", "v")):
            mv(f"L{l} MATVEC {nm}", L[nm], lay["xb"], lay[dst])
        emit(f"L{l} ROPE q", op=OP["ROPE"], a=lay["q"], n=dim)
        emit(f"L{l} ROPE k", op=OP["ROPE"], a=lay["k"], n=kv)
        emit(f"L{l} KVSTORE", op=OP["KVSTORE"], a=lay["k"], c=lay["v"], l=kvl[l])
        emit(f"L{l} ATTN", op=OP["ATTN"], a=lay["q"], b=lay["att"], l=kvl[l], M=L["MA"], S=L["SA"])
        mv(f"L{l} MATVEC wo +=", L["wo"], lay["att"], 0, "RESADD")

    def ffn_block(l, L, lo=0, hi=None, first=True):
        """dense FFN, or a mixture-of-experts layer (or the experts lo..hi-1 of it on this die)"""
        if first:
            emit(f"L{l} NORM ffn", op=OP["NORM"], b=lay["xb2"], c=add_norm(L["n2"]), n=dim, S=L["n2"]["SC"])
        sb = len(silu)
        silu.extend(int(v) & 0xFFFF for v in L["SILU"])
        lh = c.expert_hidden if L["moe"] else c.hidden_dim       # this layer's FFN width

        def ffn(tag, E, slot=0, gated=False, bases=None):
            for nm, dst in (("w1", "h1"), ("w3", "h3")):
                wb, rb, cw, grp = bases[nm] if bases else (*mats_e[nm], 0)
                emit(f"L{l} MATVEC {nm}{tag}", op=OP["MATVEC"], a=lay["xb2"], b=lay[dst], w=wb, rq=rb, n=lh, cw=cw,
                     mode=MODE["ACT"], l=slot, c=grp)
            emit(f"L{l} SILU*{tag}", op=OP["SILU"], a=lay["h1"], c=lay["h3"], b=lay["hb"], n=lh, lut=sb,
                 M=L["MH"], S=L["SH"], l=slot)
            wb, rb, cw, grp = bases["w2"] if bases else (*mats_e["w2"], 0)
            emit(f"L{l} MATVEC w2{tag} +=", op=OP["MATVEC"], a=lay["hb"], w=wb, rq=rb, n=dim, cw=cw,
                 mode=MODE["GRES" if gated else "RESADD"], l=slot, c=grp)

        if not L["moe"]:
            mats_e = {k: add_matrix(L[k]["W"], L[k]["M"], L[k]["S"]) for k in ("w1", "w3", "w2")}
            ffn("", L)
            return
        hi = c.n_experts if hi is None else hi
        if first:
            for si, E in enumerate(L["shared"]):
                mats_e = {k: add_matrix(E[k]["W"], E[k]["M"], E[k]["S"]) for k in ("w1", "w3", "w2")}
                ffn(f" shared{si}", E)
        rw, rrq, rcw = add_matrix(L["wr"]["W"], L["wr"]["M"], L["wr"]["S"])
        part = "" if (lo, hi) == (0, c.n_experts) else f", experts {lo}-{hi - 1} here"
        rng = dict(b=lo, e=0 if hi == c.n_experts else hi)
        if c.router == "sigmoid":       # sigmoid table in the SiLU ROM, selection bias in the bias ROM
            sgb, rbb = len(silu), len(rbias)
            silu.extend(int(v) & 0xFFFF for v in L["SIG"])
            rbias.extend(int(v) & 0xFFFFFF for v in L["RB"])
            emit(f"L{l} ROUTE sigmoid top-{c.top_k} of {c.n_experts}{part}", op=OP["ROUTE"], a=lay["xb2"], w=rw,
                 rq=rrq, n=c.n_experts, cw=rcw, lut=sgb, c=rbb, **rng)
        else:
            emit(f"L{l} ROUTE top-{c.top_k} of {c.n_experts}{part}", op=OP["ROUTE"], a=lay["xb2"], w=rw, rq=rrq,
                 n=c.n_experts, cw=rcw, M=L["MG"], S=L["SG"], **rng)
        # the experts held here, back to back: expert e starts at base + (e - lo) * groups * cw
        bases = {}
        for nm in ("w1", "w3", "w2"):
            first_ = None
            for e in range(lo, hi):
                if dry:          # shapes only: do not quantize experts just to count their ROM words
                    sh = (lh, dim) if nm != "w2" else (dim, lh)
                    E = {nm: dict(W=_Shape(sh), M=None, S=None)}
                else:
                    E = L["experts"][e]
                wb, rb, cw = add_matrix(E[nm]["W"], E[nm]["M"], E[nm]["S"])
                grp = -(-E[nm]["W"].shape[0] // nb)
                if first_ is None:
                    first_ = (wb, rb, cw, grp)
                assert wb == first_[0] + (e - lo) * grp * cw and rb == first_[1] + (e - lo) * grp
            bases[nm] = first_
        for j in range(c.top_k):
            ffn(f" expert slot {j}", None, slot=j + 1, gated=True, bases=bases)

    # ---- the work of this die (default: the whole model on one die)
    V = len(q.ME)
    if items is None:
        items = [("embed",)]
        for l in range(c.n_layers):
            items += [("attn", l), ("ffn", l, 0, None, True)]
        items += [("head", 0, V, True)]
    for it in items:
        if it[0] == "attn":
            kvl[it[1]] = len(kvl)
    # what arrives from the previous die: residual x; with a layer or classifier split across dies
    # also the activation the next part works on (xb2 / xf) and the best logit so far
    k0 = items[0]
    if k0[0] == "embed" and len(k0) == 1:
        xin = 0
    elif k0[0] == "ffn" and not k0[4]:
        xin = XIN_X | XIN_ACT
        emit("XIN residual + normalized FFN input", op=OP["XIN"], mode=xin, b=lay["xb2"], n=dim)
    elif k0[0] == "head" and not k0[3]:
        xin = XIN_ACT | XIN_BEST
        emit("XIN final-normalized x + best logit so far", op=OP["XIN"], mode=xin, b=lay["xf"], n=dim)
    else:
        xin = XIN_X
        emit("XIN residual", op=OP["XIN"], mode=xin, n=dim)
    kl = items[-1]
    aout = lay["xb2"] if kl[0] == "ffn" else lay["xf"]       # activation handed to the next die
    tied = np.array_equal(q.EMB, q.WCLS)
    heads = [it for it in items if it[0] == "head"]
    whole_head = heads and (heads[0][1], heads[0][2]) == (0, V)
    head_base = None
    for it in items:
        if it[0] != "embed":
            continue
        elo, ehi = (it[1], it[2]) if len(it) > 1 else (0, V)
        if tied and whole_head and (elo, ehi) == (0, V):          # one table: embedding and classifier
            head_base, wcls_rq, wcls_cw = add_matrix(q.WCLS, q.ML, np.zeros(len(q.ML), np.int64), rom=crom, lb=8)
            emb_base = head_base
        else:
            emb_base, _, wcls_cw = add_matrix(q.EMB[elo:ehi], q.ME[elo:ehi], q.SE[elo:ehi], rom=crom, lb=8)
            del rq[-(-(ehi - elo) // nb):]
        emb_rq = rq_rows(q.ME[elo:ehi], q.SE[elo:ehi])
        rng = "" if (elo, ehi) == (0, V) else f" (rows {elo}-{ehi - 1} here; other tokens pass through)"
        emit("EMBED" + rng, op=OP["EMBED"], w=emb_base, rq=emb_rq, n=dim, cw=wcls_cw, b=elo, e=0 if ehi == V else ehi)
    for it in items:
        if it[0] == "attn":
            attention(it[1], q.layers[it[1]])
        elif it[0] == "ffn":
            ffn_block(it[1], q.layers[it[1]], it[2], it[3], it[4])
        elif it[0] == "head":
            _, lo, hi, first = it
            if first:
                nf = add_norm(q.nf)
                emit("NORM final", op=OP["NORM"], b=lay["xf"], c=nf, n=dim, S=q.nf["SC"])
            if head_base is None:
                head_base, wcls_rq, wcls_cw = add_matrix(q.WCLS[lo:hi], q.ML[lo:hi], np.zeros(hi - lo, np.int64),
                                                         rom=crom, lb=8)
            emit(f"MATVEC wcls rows {lo}-{hi - 1} -> argmax", op=OP["MATVEC"], a=lay["xf"], w=head_base,
                 rq=wcls_rq, n=hi - lo, cw=wcls_cw, mode=MODE["LOGITS"], e=lo, b=0 if first else 1)
    emit("END", op=OP["END"])
    n_attn = max(len(kvl), 1)
    # KV cache: each attention layer on this die gets a ring of W positions (W = its window, or
    # the whole context), stored as ceil(W / ppc) words starting at word KVB[i]
    kvw = [c.window(l) for l in sorted(kvl, key=kvl.get)] or [c.seq_len]
    for l, w_ in zip(sorted(kvl, key=kvl.get), kvw):
        assert w_ % ppc == 0, f"layer {l}: attention window {w_} must be a multiple of ppc={ppc}"
    kvb = [sum(w_ // ppc for w_ in kvw[:i]) for i in range(len(kvw))]
    kv_words = sum(w_ // ppc for w_ in kvw)

    hs = HSK
    params = dict(AB=AB, XW=p.XW, FX=p.FX, RL=p.RL, MANT=p.MANT, NT=p.NT, ROPE_F=p.ROPE_F, UF=p.UF,
                  EXPF=p.EXPF, RECF=p.RECF, DIM=dim, KVD=kv, HID=hid, NL=n_attn, KVW=kvw, KVB=kvb, KVG=kv_words, NH=c.n_heads,
                  NKVH=1 if mla else c.n_kv_heads, KVMUL=c.n_heads if mla else c.kv_mul, HS=hs, SEQ=c.seq_len, VOCAB=c.vocab_size,
                  DIVM=q.DIVM, DIVS=q.DIVS, EPS=q.EPS, SLSH=q.SLSH, AOFF=q.AOFF, N_ACT=n_act,
                  N_PROG=len(prog), N_W=len(wrom), N_RQ=len(rq), N_NC=(-(-len(nc) // 8) + rr) * 8, N_SILU=len(silu),
                  IW=IW, lay=lay, NB=nb, AP=ap, HW=hs // P_LANES, NPASS=c.n_heads // ap, KSL=kv // P_LANES, WPC=wpc, PPC=ppc, WBL=WBL, N_C=len(crom), R=rr,
                  NE=max(c.n_experts, 1), TOPK=max(c.top_k, 1), GF=p.GF, RHS=q.RHS, VFK=int(mla),
                  RSIG=int(c.router == "sigmoid"), RNORM=int(c.norm_topk), NGRP=max(c.n_group, 1),
                  TKG=max(c.topk_group, 1), N_RB=max(len(rbias), 1), AOUT=aout, XIN=xin)
    if c.moe:
        assert c.n_experts % max(c.n_group, 1) == 0, "experts must split evenly into groups"
    rsq = [int(v) for v in q.RSQ]
    exp2 = [int(v) for v in q.EXP2]
    cos = [int(v) & 0xFFFF for v in q.COS.reshape(-1)]
    sin = [int(v) & 0xFFFF for v in q.SIN.reshape(-1)]
    stats = dict(weight_rom_bits=(len(wrom) * 8 * WBL + len(crom) * 64) * nb * rr, rq_rom_bits=len(rq) * 24 * nb, nc_bits=len(nc) * 16,
                 silu_bits=len(silu) * 16, rsq_bits=len(rsq) * 25, exp_bits=len(exp2) * 16,
                 rope_bits=2 * len(cos) * 16, prog_bits=len(prog) * IW,
                 kv_cache_bits=(1 if mla else 2) * sum(kvw) * kv * AB, act_bits=n_act * AB,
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
