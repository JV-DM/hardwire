"""Integer arithmetic of the LLM chip, and its bit-exact golden model.

Everything the hardware does is defined here with integers only.
The Verilog engine must reproduce `IntLlama.step()` exactly.

Number formats
--------------
  weights        int8, one scale per output row
  residual x     signed XW-bit fixed point, FX fractional bits
  vectors fed to matrix units (xb, att, hb, final)      int8, static scale
  q, k, v, h1, h3                                       int8, static scale
  KV cache       int8 (k after RoPE)

Non-linear blocks (all table based)
-----------------------------------
  RMSNorm   sum of squares -> mean -> 1/sqrt via normalize + 1024-entry LUT
  RoPE      cos/sin table, Q14
  softmax   max-subtract, exp2 via 256-entry LUT + shift, one reciprocal
            per head (integer divide), weighted sum of V
  SiLU      256-entry LUT indexed by the int8 h1 value
  argmax    over per-row-rescaled logits
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .model import FloatLlama, LlamaWeights, generate

I64 = np.int64


def _mq(m: float, mbits: int = 16):
    """M, S with M / 2^S ~= m, M < 2^(mbits-1)."""
    if m <= 0:
        return 0, 0
    lim = (1 << (mbits - 1)) - 1
    s = int(np.floor(np.log2(lim / m)))
    s = max(0, min(s, 62))
    M = int(round(m * (1 << s)))
    while M > lim and s > 0:
        s -= 1
        M = int(round(m * (1 << s)))
    return M, s


def _rshift_round(v, s):
    """round-half-up arithmetic shift (works on numpy int64 arrays and ints)."""
    if np.isscalar(s) and s == 0:
        return v
    return (v + (np.left_shift(1, np.maximum(s - 1, 0)) * (s > 0))) >> s


@dataclass
class Params:
    FX: int = 10          # residual fractional bits
    XW: int = 20          # residual width (saturating)
    RL: int = 24          # rsqrt LUT scale
    MANT: int = 10        # rsqrt mantissa bits (LUT has 2^MANT entries)
    NT: int = 12          # normalized value fraction bits
    ROPE_F: int = 14      # cos/sin fraction bits
    UF: int = 8           # softmax log2-domain fraction bits
    EXPF: int = 15        # exp LUT fraction bits
    RECF: int = 31        # reciprocal fraction bits
    MBITS: int = 16       # requant multiplier bits
    CBITS: int = 16       # norm gamma-constant bits
    margin: float = 1.0   # calibration margin on activation maxima
    AB: int = 12          # activation bits (vectors, q/k/v, KV cache, h1/h3/hb)
    SLB: int = 10         # SiLU LUT index bits (top bits of h1)
    WB: int = 8           # transformer weight bits (2 = ternary); embedding/classifier stay int8
    GF: int = 15          # mixture-of-experts gate fraction bits


def qrow(W: np.ndarray, qmax: int = 127):
    """per-row symmetric quantization to [-qmax, qmax] (qmax=1: ternary). Returns (Wq, scale per row)."""
    amax = np.abs(W).max(axis=1)
    s = np.where(amax > 0, amax / qmax, 1.0)
    return np.clip(np.round(W / s[:, None]), -qmax, qmax).astype(I64), s


class IntLlama:
    def __init__(self, W: LlamaWeights, calib_prompts: List[List[int]], p: Params = Params(), calib_steps=200):
        self.W, self.c, self.p = W, W.cfg, p
        c = self.c
        self._calibrate(calib_prompts, calib_steps)
        P = p
        # --- static tables -----------------------------------------------------------
        self.RSQ = np.array([0] + [int(round((1 << P.RL) / np.sqrt(m))) for m in range(1, 1 << P.MANT)], I64)
        self.EXP2 = np.array([int(round((1 << P.EXPF) * 2.0 ** (-f / (1 << P.UF)))) for f in range(1 << P.UF)], I64)
        hs = c.head_size
        pos = np.arange(c.seq_len)[:, None]
        j = np.arange(hs // 2)[None, :]
        freq = 1.0 / np.power(10000.0, (2 * j) / hs)
        ang = pos * freq
        self.COS = np.round(np.cos(ang) * (1 << P.ROPE_F)).astype(I64)    # (seq, hs/2)
        self.SIN = np.round(np.sin(ang) * (1 << P.ROPE_F)).astype(I64)
        dvs = 16
        self.DIVM, self.DIVS = int(round((1 << dvs) / c.dim)), dvs
        self.EPS = int(round(1e-5 * (1 << (2 * P.FX))))
        # --- weights -----------------------------------------------------------------
        S = self.s
        self.layers = []
        qmax = (1 << (P.WB - 1)) - 1

        def qmat(Wf, s_in, s_out, kind):
            Wq, sw = qrow(Wf, qmax)
            ms = [_mq(s_in * sw[r] / s_out, P.MBITS) for r in range(len(sw))]
            return dict(W=Wq, M=np.array([m for m, _ in ms], I64), S=np.array([s for _, s in ms], I64), kind=kind)

        for l in range(c.n_layers):
            L = {}
            ffn = [("w1", S[f"L{l}.xb2"], S[f"L{l}.h1"], "act"), ("w3", S[f"L{l}.xb2"], S[f"L{l}.h3"], "act"),
                   ("w2", S[f"L{l}.hb"], 2.0 ** -P.FX, "res")]
            for name, s_in, s_out, kind in (("wq", S[f"L{l}.xb"], S[f"L{l}.q"], "act"),
                                            ("wk", S[f"L{l}.xb"], S[f"L{l}.k"], "act"),
                                            ("wv", S[f"L{l}.xb"], S[f"L{l}.v"], "act"),
                                            ("wo", S[f"L{l}.v"], 2.0 ** -P.FX, "res")) + (() if c.moe else tuple(ffn)):
                L[name] = qmat(getattr(W, name)[l], s_in, s_out, kind)
            if c.moe:
                # experts share the layer's h1 / h3 / hb scales (calibrated over all experts),
                # so one SiLU table and one gating rule serve them all
                L["experts"] = [{nm: qmat(getattr(W, nm)[l][e], si, so, k) for nm, si, so, k in ffn}
                                for e in range(c.n_experts)]
                L["shared"] = [{nm: qmat(getattr(W, "ws" + nm[1])[l][e], si, so, k) for nm, si, so, k in ffn}
                               for e in range(c.n_shared)]
                L["wr"] = qmat(W.wr[l], S[f"L{l}.xb2"], S[f"L{l}.rl"], "act")
                # gate softmax in the log2 domain, like attention: u = d * s_rl * log2(e) * 2^UF
                L["MG"], L["SG"] = _mq(S[f"L{l}.rl"] * np.log2(np.e) * (1 << P.UF), P.MBITS)
            L["n1"] = self._norm_consts(W.rms_att[l], S[f"L{l}.xb"])
            L["n2"] = self._norm_consts(W.rms_ffn[l], S[f"L{l}.xb2"])
            # softmax: u = d * A * 2^UF, A = sq*sk*log2(e)/sqrt(hs)
            A = S[f"L{l}.q"] * S[f"L{l}.k"] * np.log2(np.e) / np.sqrt(hs)
            L["MA"], L["SA"] = _mq(A * (1 << P.UF), P.MBITS)
            # SiLU LUT on int8 h1, output int16 scale s_sl
            s1 = S[f"L{l}.h1"]
            self.SLSH = max(0, P.AB - P.SLB)
            self.AOFF = 1 << (P.AB - 1 - self.SLSH)
            # bucket i covers h1 in [i*2^SLSH, (i+1)*2^SLSH): evaluate at its centre
            xs = (np.arange(-self.AOFF, self.AOFF) * (1 << self.SLSH) + ((1 << self.SLSH) - 1) / 2.0) * s1
            sl = xs / (1 + np.exp(-xs))
            s_sl = np.abs(sl).max() / 32767.0
            L["SILU"] = np.round(sl / s_sl).astype(I64)          # index = h1 + 128
            L["MH"], L["SH"] = _mq(s_sl * S[f"L{l}.h3"] / S[f"L{l}.hb"], P.MBITS)
            self.layers.append(L)
        self.nf = self._norm_consts(W.rms_final, S["final"])
        Wc, swc = qrow(W.wcls)
        self.WCLS = Wc
        self.ML = np.round(swc / swc.max() * (1 << 15)).astype(I64)
        Wemb, swe = qrow(W.tok_emb)
        self.EMB = Wemb
        ms = [_mq(swe[r] * (1 << P.FX), P.MBITS) for r in range(len(swe))]
        self.ME = np.array([m for m, _ in ms], I64)
        self.SE = np.array([s for _, s in ms], I64)
        self.reset()

    # ------------------------------------------------------------------ calibration
    def _calibrate(self, prompts, steps):
        f = FloatLlama(self.W)
        f.trace = {}
        for pr in prompts:
            g = FloatLlama(self.W)
            g.trace = f.trace
            generate(g, pr, min(steps, self.c.seq_len))
        self.s = {}
        for k, v in f.trace.items():
            a = np.abs(np.array(v))
            if k.endswith(".q") or k.endswith(".k"):
                # RoPE mixes pairs: bound by the pair norm
                a2 = np.array(v).reshape(len(v), -1, 2)
                a = np.sqrt((a2 ** 2).sum(-1))
            self.s[k] = max(float(a.max()) * self.p.margin, 1e-6) / ((1 << (self.p.AB - 1)) - 1)

    def _norm_consts(self, g, s_out):
        P = self.p
        ratio = np.abs(g).max() / s_out                      # max |C| / 2^(SC-NT)
        SC = P.NT + (P.CBITS - 1) - int(np.ceil(np.log2(max(ratio, 1e-9)))) - 1
        C = np.round(g / s_out * 2.0 ** (SC - P.NT)).astype(I64)
        assert np.abs(C).max() < (1 << (P.CBITS - 1)), "gamma constant overflow"
        return dict(C=C, SC=SC)

    # ------------------------------------------------------------------ primitives
    def reset(self):
        c = self.c
        self.KC = np.zeros((c.n_layers, c.seq_len, c.kv_dim), I64)
        self.VC = np.zeros((c.n_layers, c.seq_len, c.kv_dim), I64)

    def sat(self, v, bits):
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        return np.clip(v, lo, hi)

    def rsqrt(self, mean: int):
        P = self.p
        nb = int(mean).bit_length()
        e = max(0, nb - P.MANT)
        e += e & 1
        m = mean >> e
        return int(self.RSQ[m]) >> (e // 2)

    def rmsnorm(self, x, n):
        P = self.p
        ss = int(np.sum(x * x))
        mean = ((ss * self.DIVM) >> self.DIVS) + self.EPS
        r = self.rsqrt(max(mean, 1))
        t = (x * r) >> (P.RL - P.NT)
        return self.sat(_rshift_round(t * n["C"], n["SC"]), self.p.AB), r

    def matvec(self, Wd, v):
        acc = Wd["W"] @ v
        return acc, _rshift_round(acc * Wd["M"], Wd["S"])

    def rope(self, v, pos, n):
        P = self.p
        hs = self.c.head_size
        out = v.copy()
        cs, sn = self.COS[pos], self.SIN[pos]
        for i in range(0, n, 2):
            j = (i % hs) // 2
            a, b = int(v[i]), int(v[i + 1])
            out[i] = (a * cs[j] - b * sn[j] + (1 << (P.ROPE_F - 1))) >> P.ROPE_F
            out[i + 1] = (a * sn[j] + b * cs[j] + (1 << (P.ROPE_F - 1))) >> P.ROPE_F
        return self.sat(out, self.p.AB)

    # ------------------------------------------------------------------ one token
    def step(self, tok: int, pos: int, trace: Dict = None):
        c, P = self.c, self.p
        hs = c.head_size
        x = self.sat(_rshift_round(self.EMB[tok] * self.ME[tok], int(self.SE[tok])), P.XW)
        for l, L in enumerate(self.layers):
            xb, r1 = self.rmsnorm(x, L["n1"])
            q = self.sat(self.matvec(L["wq"], xb)[1], self.p.AB)
            k = self.sat(self.matvec(L["wk"], xb)[1], self.p.AB)
            v = self.sat(self.matvec(L["wv"], xb)[1], self.p.AB)
            q = self.rope(q, pos, c.dim)
            k = self.rope(k, pos, c.kv_dim)
            self.KC[l, pos] = k
            self.VC[l, pos] = v
            att = np.zeros(c.dim, I64)
            for h in range(c.n_heads):
                kvh = (h // c.kv_mul) * hs
                qh = q[h * hs:(h + 1) * hs]
                sc = self.KC[l, :pos + 1, kvh:kvh + hs] @ qh            # int scores
                d = sc.max() - sc
                u = (d * L["MA"]) >> L["SA"]
                ip, fp = u >> P.UF, u & ((1 << P.UF) - 1)
                e = np.where(ip < 32, self.EXP2[fp] >> np.minimum(ip, 31), 0)
                tot = int(e.sum())
                rec = (1 << P.RECF) // tot
                num = e @ self.VC[l, :pos + 1, kvh:kvh + hs]
                att[h * hs:(h + 1) * hs] = self.sat((num * rec + (1 << (P.RECF - 1))) >> P.RECF, self.p.AB)
            o = self.matvec(L["wo"], att)[1]
            x = self.sat(x + o, P.XW)
            xb2, r2 = self.rmsnorm(x, L["n2"])
            if c.moe:
                x = self.moe(L, x, xb2, trace, l)
                h1 = h3 = hb = o2 = np.zeros(1, I64)
                continue
            h1, h3, hb, o2 = self.ffn(L, L, xb2)
            x = self.sat(x + o2, P.XW)
            if trace is not None:
                for nm, val in (("xb", xb), ("q", q), ("k", k), ("v", v), ("att", att), ("x_mid", x - o2),
                                ("xb2", xb2), ("h1", h1), ("h3", h3), ("hb", hb), ("x_out", x)):
                    trace.setdefault(f"L{l}.{nm}", []).append(np.array(val))
        xf, _ = self.rmsnorm(x, self.nf)
        acc = self.WCLS @ xf
        logits = acc * self.ML
        if trace is not None:
            trace.setdefault("final", []).append(xf)
            trace.setdefault("acc", []).append(acc)
        return logits

    def ffn(self, L, E, xb2):
        """SwiGLU FFN with the layer's tables L and the weights E (the layer or one expert)"""
        h1 = self.sat(self.matvec(E["w1"], xb2)[1], self.p.AB)
        h3 = self.sat(self.matvec(E["w3"], xb2)[1], self.p.AB)
        sl = L["SILU"][(h1 >> self.SLSH) + self.AOFF]
        hb = self.sat(_rshift_round(sl * h3 * L["MH"], L["SH"]), self.p.AB)
        o2 = self.matvec(E["w2"], hb)[1]
        return h1, h3, hb, o2

    def route(self, L, xb2):
        """router logits -> top-k experts (ties: lowest index) -> gates (Q GF, sum ~ 2^GF)"""
        P = self.p
        rl = self.sat(self.matvec(L["wr"], xb2)[1], P.AB)
        sel = []
        for _ in range(self.c.top_k):
            best = None
            for e in range(len(rl)):
                if e not in sel and (best is None or rl[e] > rl[best]):
                    best = e
            sel.append(best)
        ex = []
        for e in sel:
            u = (int(rl[sel[0]] - rl[e]) * L["MG"]) >> L["SG"]
            ip, fp = u >> P.UF, u & ((1 << P.UF) - 1)
            ex.append(int(self.EXP2[fp]) >> ip if ip < 32 else 0)
        rec = (1 << P.RECF) // sum(ex)
        g = [(e_ * rec + (1 << (P.RECF - P.GF - 1))) >> (P.RECF - P.GF) for e_ in ex]
        return rl, sel, g

    def moe(self, L, x, xb2, trace=None, l=0):
        P = self.p
        for E in L["shared"]:
            x = self.sat(x + self.ffn(L, E, xb2)[3], P.XW)
        rl, sel, g = self.route(L, xb2)
        for j, e in enumerate(sel):
            o2 = self.ffn(L, L["experts"][e], xb2)[3]
            x = self.sat(x + _rshift_round(o2 * g[j], P.GF), P.XW)
        if trace is not None:
            trace.setdefault(f"L{l}.sel", []).append(np.array(sel))
            trace.setdefault(f"L{l}.x_out", []).append(np.array(x))
        return x

    # the same interface as FloatLlama for generate()
    def forward(self, tok, pos):
        return self.step(tok, pos)

    def dequant_logits(self, logits):
        return logits.astype(np.float64)

    def n_weight_bits(self):
        c = self.c
        n = c.vocab_size * c.dim
        for L in self.layers:
            n += sum(L[k]["W"].size for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3", "wr") if k in L)
            for E in L.get("experts", []) + L.get("shared", []):
                n += sum(E[k]["W"].size for k in ("w1", "w2", "w3"))
        return 8 * n
