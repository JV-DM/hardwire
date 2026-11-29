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


def _group(name, words, nb, width, aw_in, outdir, gds, seg_rows):
    parts, files, area, plans = [], [], 0.0, []
    for b, img in enumerate(_slices(words, nb, width)):
        bn = f"{name}_b{b}"
        r = B.build(img, width, bn, outdir, seg_rows=seg_rows, gds=gds)
        aw = max(1, (len(img) - 1).bit_length())
        parts.append(f"  {bn} u{b} (.clk(clk), .a(a[{aw - 1}:0]), .q(q[{(b + 1) * width - 1}:{b * width}]));")
        files.append(r["verilog"])
        area += r["macro_area_um2"]
        plans.append(r["plan"])
    top = (f"module {name}(input wire clk, input wire [{aw_in - 1}:0] a, output wire [{nb * width - 1}:0] q);\n"
           + "\n".join(parts) + "\nendmodule\n")
    return top, files, area, plans


def emit(im, outdir, gds=False, seg_rows=256):
    P = im.params
    nb, r, wbl = P["NB"], P["R"], P["WBL"]
    bl = lambda n: max(1, (int(n) - 1).bit_length())
    os.makedirs(outdir, exist_ok=True)
    tops, files, area, info = [], [], 0.0, {}
    for name, words, width, aw in (("llm_wrom", im.wrom or [0], r * 8 * wbl, bl(max(P["N_W"], 1))),
                                   ("llm_crom", im.crom, r * 64, bl(P["N_C"])),
                                   ("llm_rqrom", im.rq, 24, bl(P["N_RQ"]))):
        t, f, a, plans = _group(name, words, nb, width, aw, outdir, gds, seg_rows)
        tops.append(t)
        files += f
        area += a
        info[name] = dict(banks=nb, words=len(words), width=width, plan=str(plans[0]))
    top = os.path.join(outdir, "llm_roms.v")
    open(top, "w").write("\n".join(tops))
    return dict(files=files + [top], macro_area_um2=area, info=info)
