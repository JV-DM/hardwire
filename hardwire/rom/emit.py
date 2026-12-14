"""Emit the LLM engine's weight, classifier and requantization ROMs as mask-ROM banks.

Each engine bank b reads its own slice of every ROM word, so each slice becomes one
physical synchronous ROM (`bank.build`): bank b of the weight ROM holds bits
[b*R*8*WBL, (b+1)*R*8*WBL) of every wrom word, and so on. The generated modules
llm_wrom / llm_crom / llm_rqrom drop into llm_mems when MASK_ROM is defined.
"""
from __future__ import annotations

import os

from . import bank as B


def _slices(words, nb, width):
    m = (1 << width) - 1
    return [[(w >> (b * width)) & m for w in words] for b in range(nb)]


def _group(name, words, nb, width, aw_in, outdir, gds, seg_rows, ecc=False, flips=()):
    parts, files, area, plans, wraps = [], [], 0.0, [], []
    for b, img in enumerate(_slices(words, nb, width)):
        bn = f"{name}_b{b}"
        r = B.build(img, width, bn, outdir, seg_rows=seg_rows, gds=gds, ecc=ecc,
                    flips=[(w, bit) for (bb, w, bit) in flips if bb == b])
        aw = max(1, (len(img) - 1).bit_length())
        parts.append(f"  {bn} u{b} (.clk(clk), .a(a[{aw - 1}:0]), .q(q[{(b + 1) * width - 1}:{b * width}]), "
                     f".ce(ce_b[{b}]), .ue(ue_b[{b}]));")
        files.append(r["verilog"])
        area += r["macro_area_um2"]
        plans.append(r["plan"])
        wraps.append(r["wrapper"])
    top = (f"module {name}(input wire clk, input wire [{aw_in - 1}:0] a, output wire [{nb * width - 1}:0] q,\n"
           f"  output wire ce, output wire ue);\n  wire [{nb - 1}:0] ce_b, ue_b;\n"
           + "\n".join(parts) + "\n  assign ce = |ce_b;\n  assign ue = |ue_b;\nendmodule\n")
    return top, files, area, plans, wraps


def emit(im, outdir, gds=False, seg_rows=256, ecc=False, flips=None):
    """ecc: SECDED check bits in every ROM word (bank.ecc_encode), corrected on the way out;
    flips: {rom name: [(bank, word, stored bit)]} defects to model (tests)"""
    P = im.params
    flips = flips or {}
    nb, r, wbl = P["NB"], P["R"], P["WBL"]
    bl = lambda n: max(1, (int(n) - 1).bit_length())
    os.makedirs(outdir, exist_ok=True)
    tops, files, area, info, wraps = [], [], 0.0, {}, []
    for name, words, width, aw in (("llm_wrom", im.wrom or [0], r * 8 * wbl, bl(max(P["N_W"], 1))),
                                   ("llm_crom", im.crom, r * 64, bl(P["N_C"])),
                                   ("llm_rqrom", im.rq, 24, bl(P["N_RQ"]))):
        t, f, a, plans, w = _group(name, words, nb, width, aw, outdir, gds, seg_rows, ecc, flips.get(name, ()))
        tops.append(t)
        files += f
        wraps += w
        area += a
        info[name] = dict(banks=nb, words=len(words), width=width, plan=str(plans[0]),
                          stored_width=B.ecc_width(width) if ecc else width)
    top = os.path.join(outdir, "llm_roms.v")
    open(top, "w").write("\n".join(tops))
    return dict(files=files + [top], synth_files=wraps + [top], macro_area_um2=area, info=info)


def emit_tables(im, outdir, gds=False, seg_rows=256):
    """The SiLU/sigmoid table and the RoPE cos/sin tables as mask ROMs read in the same cycle
    (bank.wrapper_verilog comb=True). The engine has 8R SiLU read ports and R RoPE ports: each
    port is one copy of the same module, so the array layout is generated once per table."""
    os.makedirs(outdir, exist_ok=True)
    pack4 = lambda v: [sum(v[i + k] << (16 * k) for k in range(4)) for i in range(0, len(v), 4)]
    files, area, info, wraps = [], 0.0, {}, []
    for name, img, width in (("llm_silu_rom", im.silu, 16), ("llm_cos_rom", pack4(im.cos), 64),
                             ("llm_sin_rom", pack4(im.sin), 64)):
        r = B.build(img, width, name, outdir, seg_rows=seg_rows, gds=gds, comb=True)
        files.append(r["verilog"])
        wraps.append(r["wrapper"])
        area += r["macro_area_um2"]
        info[name] = dict(words=len(img), width=width, plan=str(r["plan"]), macros=r["macros"])
    return dict(files=files, synth_files=wraps, macro_area_um2=area, info=info)
