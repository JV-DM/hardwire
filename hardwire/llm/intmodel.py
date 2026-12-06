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

from .model import rope_freq, FloatLlama, LlamaWeights, generate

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


def _mq_vec(m, mbits: int = 16):
    """_mq for an array of multipliers (same results, element by element)"""
    m = np.asarray(m, np.float64)
    lim = (1 << (mbits - 1)) - 1
    pos = m > 0
    mm = np.where(pos, m, 1.0)
    s = np.clip(np.floor(np.log2(lim / mm)), 0, 62).astype(np.int64)
    with np.errstate(invalid="ignore", over="ignore"):
        M = np.round(mm * np.exp2(s.astype(np.float64))).astype(np.int64)
    while True:
        bad = (M > lim) & (s > 0)
        if not bad.any():
            break
        s = np.where(bad, s - 1, s)
        M = np.where(bad, np.round(mm * np.exp2(s.astype(np.float64))).astype(np.int64), M)
    return np.where(pos, M, 0), np.where(pos, s, 0)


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


class _Acc:
    def __init__(self, pair):
        self.m, self.pair = 0.0, pair

    def append(self, v):
        v = np.asarray(v, np.float64)
        a = np.sqrt((v.reshape(-1, 2) ** 2).sum(-1)) if self.pair else np.abs(v)   # RoPE mixes pairs
        self.m = max(self.m, float(a.max()) if a.size else 0.0)


class _MaxTrace(dict):
    """FloatLlama trace that keeps only the largest magnitude seen per activation"""

    def setdefault(self, k, default=None):
        if k not in self:
            self[k] = _Acc(k.endswith((".q", ".k", ".qpe", ".kpe")))
        return self[k]


class _Lazy:
    """a list whose items are built on first use; keeps at most `keep` of them (0: all)"""

    def __init__(self, make, n, keep=0):
        self.make, self.n, self.keep, self.items = make, n, keep, {}

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError(i)
        if i not in self.items:
            if self.keep and len(self.items) >= self.keep:
                self.items.pop(next(iter(self.items)))
            self.items[i] = self.make(i)
        return self.items[i]

    def __iter__(self):
        return (self[i] for i in range(self.n))


def _Layers(q, keep=0):
    return _Lazy(q._build_layer, q.c.n_layers, keep)


def qrow(W: np.ndarray, qmax: int = 127):
    """per-row symmetric quantization to [-qmax, qmax] (qmax=1: ternary). Returns (Wq, scale per row)."""
    amax = np.abs(W).max(axis=1)
    s = np.where(amax > 0, amax / qmax, 1.0)
    return np.clip(np.round(W / s[:, None]), -qmax, qmax).astype(I64), s


class IntLlama:
    def __init__(self, W: LlamaWeights, calib_prompts: List[List[int]], p: Params = Params(), calib_steps=200,
                 scales: Dict = None, cache_layers: int = 0, cache_experts: int = 0):
        """scales: activation scales from an earlier calibration (save_scales); cache_layers /
        cache_experts: how many quantized layers / experts per layer to keep in memory (0: all).
        Big models (Kimi K2) quantize each layer and each expert only when it is first used."""
        self.W, self.c, self.p = W, W.cfg, p
        self.cache_experts = cache_experts
        c = self.c
        if scales is not None:
            self.s = dict(scales)
        else:
            self._calibrate(calib_prompts, calib_steps)
        P = p
        # --- static tables -----------------------------------------------------------
        self.RSQ = np.array([0] + [int(round((1 << P.RL) / np.sqrt(m))) for m in range(1, 1 << P.MANT)], I64)
        self.EXP2 = np.array([int(round((1 << P.EXPF) * 2.0 ** (-f / (1 << P.UF)))) for f in range(1 << P.UF)], I64)
        hs = c.head_size
        self.RHS = c.rope_dim if c.mla else hs          # rotary segment length
        pos = np.arange(c.seq_len)[:, None]
        freq = np.array([float(rope_freq(W, j)) for j in range(self.RHS // 2)])[None, :]
        ang = pos * freq
        self.COS = np.round(np.cos(ang) * (1 << P.ROPE_F)).astype(I64)    # (seq, hs/2)
        self.SIN = np.round(np.sin(ang) * (1 << P.ROPE_F)).astype(I64)
        dvs = 16
        self.DIVM, self.DIVS = int(round((1 << dvs) / c.dim)), dvs
        self.EPS = int(round(1e-5 * (1 << (2 * P.FX))))
        # --- weights (quantized layer by layer, on demand) -----------------------------
        S = self.s
        qmax = (1 << (P.WB - 1)) - 1
        self.SLSH = max(0, P.AB - P.SLB)
        self.AOFF = 1 << (P.AB - 1 - self.SLSH)

        def qmat(Wf, s_in, s_out, kind):
            Wq, sw = qrow(np.asarray(Wf, np.float32), qmax)
            so = np.broadcast_to(np.asarray(s_out, np.float64), sw.shape)    # per-row output scales allowed
            M_, S_ = _mq_vec(s_in * sw / so, P.MBITS)
            return dict(W=Wq.astype(np.int8 if qmax <= 127 else I64), M=M_, S=S_, kind=kind)
        self._qmat = qmat
        self.layers = _Layers(self, cache_layers)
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

    def _build_layer(self, l):
        """quantize layer l (on demand: a die only ever builds its own layers)"""
        W, c, P, S, qmat = self.W, self.c, self.p, self.s, self._qmat
        hs = c.head_size
        L = {}
        if c.mla:
            self._mla_weights(l, L)
        ffn = [("w1", S[f"L{l}.xb2"], S[f"L{l}.h1"], "act"), ("w3", S[f"L{l}.xb2"], S[f"L{l}.h3"], "act"),
               ("w2", S[f"L{l}.hb"], 2.0 ** -P.FX, "res")]
        att = () if c.mla else (("wq", S[f"L{l}.xb"], S[f"L{l}.q"], "act"),
                                ("wk", S[f"L{l}.xb"], S[f"L{l}.k"], "act"),
                                ("wv", S[f"L{l}.xb"], S[f"L{l}.v"], "act"),
                                ("wo", S[f"L{l}.v"], 2.0 ** -P.FX, "res"))
        for name, s_in, s_out, kind in att:
            L[name] = qmat(getattr(W, name)[l], s_in, s_out, kind)
        L["moe"] = c.is_moe(l)
        fw = lambda ws: dict(zip(("w1", "w2", "w3"), ws))
        if not L["moe"]:
            d_ = fw(W.dense_ffn(l))
            for nm, si, so, k in ffn:
                L[nm] = qmat(d_[nm], si, so, k)
        else:
            # experts share the layer's h1 / h3 / hb scales (calibrated over all experts),
            # so one SiLU table and one gating rule serve them all. The routed scaling factor
            # is folded into the routed experts' w2 output scale.
            rffn = [(nm, si, so / c.route_scale if nm == "w2" else so, k) for nm, si, so, k in ffn]
            L["experts"] = _Lazy(lambda e: {nm: qmat(fw(W.expert(l, e))[nm], si, so, k) for nm, si, so, k in rffn},
                                 c.n_experts, self.cache_experts)
            L["shared"] = [{nm: qmat(fw(W.shared_expert(l, e))[nm], si, so, k) for nm, si, so, k in ffn}
                           for e in range(c.n_shared)]
            L["wr"] = qmat(W.router_w(l), S[f"L{l}.xb2"], S[f"L{l}.rl"], "act")
            if c.router == "softmax":
                # gate softmax in the log2 domain, like attention: u = d * s_rl * log2(e) * 2^UF
                L["MG"], L["SG"] = _mq(S[f"L{l}.rl"] * np.log2(np.e) * (1 << P.UF), P.MBITS)
            else:
                # sigmoid of every possible logit (Q15) and the selection bias (Q15)
                xs = np.arange(-(1 << (P.AB - 1)), 1 << (P.AB - 1)) * S[f"L{l}.rl"]
                L["SIG"] = np.minimum(np.round((1 << 15) / (1 + np.exp(-xs))), 32767).astype(I64)
                L["RB"] = np.round(W.router_bias(l).astype(np.float64) * (1 << 15)).astype(I64)
                assert np.abs(L["RB"]).max() < (1 << 23), "router bias too large"
                L["MG"] = L["SG"] = 0
        L["n1"] = self._norm_consts(W.rms_att[l], S[f"L{l}.xb"])
        L["n2"] = self._norm_consts(W.rms_ffn[l], S[f"L{l}.xb2"])
        if not c.mla:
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
        return L

    # ------------------------------------------------------------------ calibration
    def _calibrate(self, prompts, steps):
        tr = _MaxTrace()                     # running maxima only: memory does not grow with the model
        for pr in prompts:
            g = FloatLlama(self.W)
            g.trace = tr
            generate(g, pr, min(steps, self.c.seq_len))
        self.s = {k: max(v.m * self.p.margin, 1e-6) / ((1 << (self.p.AB - 1)) - 1) for k, v in tr.items()}

    def save_scales(self, path):
        import json
        json.dump(self.s, open(path, "w"), indent=0)

    @staticmethod
    def load_scales(path):
        import json
        return json.load(open(path))

    def _norm_consts(self, g, s_out):
        P = self.p
        ratio = np.abs(g).max() / s_out                      # max |C| / 2^(SC-NT)
        SC = P.NT + (P.CBITS - 1) - int(np.ceil(np.log2(max(ratio, 1e-9)))) - 1
        C = np.round(g / s_out * 2.0 ** (SC - P.NT)).astype(I64)
        assert np.abs(C).max() < (1 << (P.CBITS - 1)), "gamma constant overflow"
        return dict(C=C, SC=SC)

    def _act_norm_consts(self, g, s_in, s_out, n):
        """RMSNorm of an int activation vector (MLA latents): sums of squares in activation units,
        1/n and eps given per instruction"""
        d = self._norm_consts(g, s_out)
        d.update(DM=int(round((1 << self.DIVS) / n)), EPS=int(round(1e-5 / (s_in * s_in))))
        return d

    def _mla_weights(self, l, L):
        """multi-head latent attention in the chip's form. Cached per position: K = [c_kv, k_pe]
        (kv_lora + rope_dim values, one shared key/value head); values are the c_kv part of K.
          q path   cq = W_qa xb, cqn = norm(cq), q_nope = W_qn cqn,
                   per head: q_h = [W_uk_h^T q_nope_h (kv_lora), rope(W_qpe_h cqn) (rope_dim)]
          kv path  kva = W_dkv xb, c_kv = norm(kva[:kv_lora]) in place, k_pe = rope(kva[kv_lora:])
          output   per head vo_h = W_uv_h att_h[:kv_lora];  x += W_o vo
        The two score terms must share one scale: s_qc * s_c == s_qpe * s_kpe (per-row q scales)."""
        W, c, P, S, qmat = self.W, self.c, self.p, self.s, self._qmat
        H, nd, rd, vd, C = c.n_heads, c.nope_dim, c.rope_dim, c.v_dim, c.kv_lora
        g = lambda k: S[f"L{l}.{k}"]
        if c.q_lora:
            L["wqa"] = qmat(W.wqa[l], g("xb"), g("cq"), "act")
            L["nq"] = self._act_norm_consts(W.q_norm[l], g("cq"), g("cqn"), c.q_lora)
            s_src = g("cqn")
        else:
            s_src = g("xb")
        wqb = W.wqb[l].reshape(H, nd + rd, -1)
        wkvb = W.wkvb[l].reshape(H, nd + vd, C)
        s_c, s_kpe = g("ckv"), g("kpe")
        Pd = max(g("qc") * s_c, g("qpe") * s_kpe)          # common score scale
        s_qc, s_qpe = Pd / s_c, Pd / s_kpe
        L["wqn"] = qmat(wqb[:, :nd].reshape(H * nd, -1), s_src, g("qn"), "act")
        L["wqpe"] = [qmat(wqb[h, nd:], s_src, s_qpe, "act") for h in range(H)]
        L["wuk"] = [qmat(np.ascontiguousarray(wkvb[h, :nd].T), g("qn"), s_qc, "act") for h in range(H)]
        L["wkva"] = qmat(W.wkva[l], g("xb"), np.r_[np.full(C, g("kvc")), np.full(rd, s_kpe)], "act")
        L["nkv"] = self._act_norm_consts(W.kv_norm[l], g("kvc"), s_c, C)
        L["wuv"] = [qmat(wkvb[h, nd:], s_c, g("vo"), "act") for h in range(H)]
        L["wo"] = qmat(W.wo[l], g("vo"), 2.0 ** -P.FX, "res")
        A = Pd * np.log2(np.e) * c.mla_scale
        L["MA"], L["SA"] = _mq(A * (1 << P.UF), P.MBITS)

    # ------------------------------------------------------------------ primitives
    def reset(self):
        c = self.c
        if c.mla:
            self.KC = np.zeros((c.n_layers, c.seq_len, c.kv_lora + c.rope_dim), I64)
            self.VC = None
            return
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

    def act_norm(self, v, n):
        P = self.p
        ss = int(np.sum(v * v))
        mean = ((ss * n["DM"]) >> self.DIVS) + n["EPS"]
        r = self.rsqrt(max(mean, 1))
        t = (v * r) >> (P.RL - P.NT)
        return self.sat(_rshift_round(t * n["C"], n["SC"]), P.AB)

    def matvec(self, Wd, v):
        W = Wd["W"]
        if W.size > 65536:      # big matrices through BLAS: float64 sums of int8 x int12 products are exact
            acc = np.rint(W.astype(np.float64) @ np.asarray(v, np.float64)).astype(I64)
        else:
            acc = W.astype(I64) @ v
        return acc, _rshift_round(acc * Wd["M"], Wd["S"])

    def rope(self, v, pos, n):
        P = self.p
        hs = self.RHS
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
            if c.mla:
                x = self.sat(x + self.mla(l, L, xb, pos), P.XW)
                xb2, _ = self.rmsnorm(x, L["n2"])
                if L["moe"]:
                    x = self.moe(L, x, xb2, trace, l)
                else:
                    x = self.sat(x + self.ffn(L, L, xb2)[3], P.XW)
                if trace is not None:
                    trace.setdefault(f"L{l}.x_out", []).append(np.array(x))
                continue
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
                lo = c.attn_lo(l, pos)                                # sliding window: last W positions
                sc = self.KC[l, lo:pos + 1, kvh:kvh + hs] @ qh          # int scores
                d = sc.max() - sc
                u = (d * L["MA"]) >> L["SA"]
                ip, fp = u >> P.UF, u & ((1 << P.UF) - 1)
                e = np.where(ip < 32, self.EXP2[fp] >> np.minimum(ip, 31), 0)
                tot = int(e.sum())
                rec = (1 << P.RECF) // tot
                num = e @ self.VC[l, lo:pos + 1, kvh:kvh + hs]
                att[h * hs:(h + 1) * hs] = self.sat((num * rec + (1 << (P.RECF - 1))) >> P.RECF, self.p.AB)
            o = self.matvec(L["wo"], att)[1]
            x = self.sat(x + o, P.XW)
            xb2, r2 = self.rmsnorm(x, L["n2"])
            if L["moe"]:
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

    def attend(self, l, L, q, nh, hs, kvmul, V, pos):
        """integer softmax attention of nh heads (head size hs) over cache rows 0..pos"""
        P = self.p
        att = np.zeros(nh * hs, I64)
        for h in range(nh):
            kvh = (h // kvmul) * hs
            qh = q[h * hs:(h + 1) * hs]
            lo = self.c.attn_lo(l, pos)
            sc = self.KC[l, lo:pos + 1, kvh:kvh + hs] @ qh
            d = sc.max() - sc
            u = (d * L["MA"]) >> L["SA"]
            ip, fp = u >> P.UF, u & ((1 << P.UF) - 1)
            e = np.where(ip < 32, self.EXP2[fp] >> np.minimum(ip, 31), 0)
            rec = (1 << P.RECF) // int(e.sum())
            num = e @ V[l, lo:pos + 1, kvh:kvh + hs]
            att[h * hs:(h + 1) * hs] = self.sat((num * rec + (1 << (P.RECF - 1))) >> P.RECF, P.AB)
        return att

    def mla(self, l, L, xb, pos):
        """latent attention, in the order the compiled program runs it; returns the W_o output"""
        c, AB = self.c, self.p.AB
        H, nd, rd, vd, C = c.n_heads, c.nope_dim, c.rope_dim, c.v_dim, c.kv_lora
        HSK = C + rd
        src = xb
        if c.q_lora:
            cq = self.sat(self.matvec(L["wqa"], xb)[1], AB)
            src = self.act_norm(cq, L["nq"])
        qn = self.sat(self.matvec(L["wqn"], src)[1], AB)
        q = np.zeros(H * HSK, I64)
        for h in range(H):
            q[h * HSK + C:(h + 1) * HSK] = self.sat(self.matvec(L["wqpe"][h], src)[1], AB)
        for h in range(H):
            q[h * HSK:h * HSK + C] = self.sat(self.matvec(L["wuk"][h], qn[h * nd:(h + 1) * nd])[1], AB)
        k = self.sat(self.matvec(L["wkva"], xb)[1], AB)
        k[:C] = self.act_norm(k[:C], L["nkv"])
        for h in range(H):
            q[h * HSK + C:(h + 1) * HSK] = self.rope(q[h * HSK + C:(h + 1) * HSK], pos, rd)
        k[C:] = self.rope(k[C:], pos, rd)
        self.KC[l, pos] = k
        att = self.attend(l, L, q, H, HSK, H, self.KC, pos)       # values = the cached keys
        vo = np.zeros(H * vd, I64)
        for h in range(H):
            vo[h * vd:(h + 1) * vd] = self.sat(self.matvec(L["wuv"][h], att[h * HSK:h * HSK + C])[1], AB)
        return self.matvec(L["wo"], vo)[1]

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
        if self.c.router == "sigmoid":
            return self.route_sigmoid(L, rl)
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
        return self._ascending(rl, sel, g)

    @staticmethod
    def _ascending(rl, sel, g):
        """the chosen experts run in ascending expert order (so a layer whose experts are spread over
        several dies, each holding a contiguous range, adds them to the residual in the same order)"""
        o = sorted(range(len(sel)), key=lambda j: sel[j])
        return rl, [sel[j] for j in o], [g[j] for j in o]

    def route_sigmoid(self, L, rl):
        """DeepSeek-V3 / Kimi K2 routing with integers: s = SIG[rl] (Q15), choice = s + bias (Q15);
        groups: keep the topk_group groups with the largest sum of their two best choices; top-k
        choices (ties: lowest index); gates = s / sum(s) (Q GF) or s itself without normalization"""
        P, c = self.p, self.c
        sg = L["SIG"][rl + (1 << (P.AB - 1))]
        ch = sg + L["RB"]
        E = len(rl)
        allowed = np.ones(E, bool)
        if c.n_group > 1:
            gsz = E // c.n_group
            gsc = []
            for gi in range(c.n_group):
                v = sorted(int(t) for t in ch[gi * gsz:(gi + 1) * gsz])
                gsc.append(v[-1] + v[-2])
            keep = []
            for _ in range(c.topk_group):
                best = None
                for gi in range(c.n_group):
                    if gi not in keep and (best is None or gsc[gi] > gsc[best]):
                        best = gi
                keep.append(best)
            allowed = np.repeat(np.isin(np.arange(c.n_group), keep), gsz)
        sel = []
        for _ in range(c.top_k):
            best = None
            for e in range(E):
                if allowed[e] and e not in sel and (best is None or ch[e] > ch[best]):
                    best = e
            sel.append(best)
        w = [int(sg[e]) for e in sel]
        rec = (1 << P.RECF) // max(sum(w), 1) if c.norm_topk else 1 << (P.RECF - 15)
        g = [(w_ * rec + (1 << (P.RECF - P.GF - 1))) >> (P.RECF - P.GF) for w_ in w]
        return self._ascending(rl, sel, g)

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
            n += sum(L[k]["W"].size for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3", "wr", "wqa", "wqn", "wkva")
                     if k in L)
            n += sum(m["W"].size for k in ("wqpe", "wuk", "wuv") for m in L.get(k, []))
            for E in list(L.get("experts", [])) + list(L.get("shared", [])):
                n += sum(E[k]["W"].size for k in ("w1", "w2", "w3"))
        return 8 * n
