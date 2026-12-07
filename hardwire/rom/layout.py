"""Via-programmed mask ROM for IHP SG13G2: bitcell, tap rows, precharge row, array macro.

One NMOS per bit (NOR-type ROM). Each column is a strip of N+ diffusion cut into pairs of
cells that share a grounded source contact; every cell has its own drain contact and M1
pad. A bit is 1 when a Via1 connects that drain pad to the column's Metal2 bitline, 0 when
the via is absent. The via layer is the only geometry that depends on the weights, so
every model is one via mask on the same array (the idea Ankhdjet uses on SKY130; this is
an independent layout for SG13G2 with a denser shared-source cell).

Read: the precharge row (one PMOS per bitline, gate PRE_N) pulls every bitline high;
then one wordline goes high and each column whose selected cell is programmed
discharges its bitline. The bitline pins are sampled by standard-cell logic outside the
macro (a low bitline reads as 1).

Coordinates are in microns on the 5 nm grid; all values below are taken from the
SG13G2 layout rules (Act, Gat, Cnt, M1, V1, Mn, NW, pSD sections).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import klayout.db as kdb

L = dict(Activ=(1, 0), GatPoly=(5, 0), Cont=(6, 0), Metal1=(8, 0), Metal1_pin=(8, 2),
         Via1=(19, 0), Metal2=(10, 0), Metal2_pin=(10, 2), NWell=(31, 0), pSD=(14, 0),
         prBoundary=(189, 4), Metal1_text=(8, 25), Metal2_text=(10, 25),
         Via2=(29, 0), Metal3=(30, 0), Metal3_pin=(30, 2), Metal3_text=(30, 25),
         Via3=(49, 0), Metal4=(50, 0), Metal4_pin=(50, 2), Metal4_text=(50, 25))

# routable views: wordlines and PRE_N leave the array on Metal3 stubs ending at the right edge,
# bitline pins are BL_PIN_H tall on Metal2 at the top edge, power comes in on two Metal4 straps
# on the left edge (VDD outside, VSS inside) for the chip power grid to land on
BL_PIN_H = 2.0
TRACK_Y = 0.42          # Metal3 track pitch of the chip (make_tracks), offset 0
VSS_M4 = (-1.40, -0.40)
VDD_M4 = (-2.80, -1.80)


@dataclass(frozen=True)
class Rules:
    act_w: float = 0.30        # cell transistor width (>= Cont 0.16 + 2 * Cnt.c 0.07)
    act_space: float = 0.21    # Act.b
    gate_l: float = 0.13       # Gat.a
    cont: float = 0.16         # Cnt.a
    cont_act: float = 0.07     # Cnt.c
    cont_gate: float = 0.11    # Cnt.f
    gate_endcap: float = 0.18  # Gat.c
    m1_pad_w: float = 0.30     # drain pad: Via1 endcap 0.05 each side, area >= M1.d 0.09
    m1_pad_h: float = 0.31
    m1_line: float = 0.26      # source / tap / VDD strips (Cont + 0.05 each side)
    via1: float = 0.19         # V1.a
    m2_w: float = 0.20         # Mn.a (encloses Via1 by Mn.c = 0.005 per side)
    col_pitch: float = 0.51    # max(Act.b + act_w, M1.b + pad, Mn.b + m2_w)
    psd_gate: float = 0.30     # pSD.i / pSD.j
    psd_act_nw: float = 0.18   # pSD.c
    psd_act_pw: float = 0.03   # pSD.c1
    nw_act: float = 0.31       # NW.c / NW.d
    nw_tie: float = 0.24       # NW.e
    poly_pad: float = 0.30     # GatPoly around a Cont (Cnt.d 0.07)
    tap_every: int = 16        # cell pairs between substrate-tap rows

    @property
    def pair_h(self):          # D | G | S | G | D, with Activ ends
        r = self
        return 2 * r.cont_act + 3 * r.cont + 4 * r.cont_gate + 2 * r.gate_l

    @property
    def pair_pitch(self):
        return self.pair_h + self.act_space

    @property
    def tap_h(self):           # extra height of one tap row
        return self.act_w + self.act_space


R = Rules()


def _box(cell, layer, x0, y0, x1, y1):
    cell.shapes(layer).insert(kdb.DBox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))


class RomLayout:
    """Array of nrows x ncols bits with one precharge row at the bottom."""

    def __init__(self, bits, name="rom", rules: Rules = R):
        self.bits = [[int(b) for b in row] for row in bits]
        self.nrows, self.ncols = len(bits), len(bits[0])
        assert self.nrows % 2 == 0, "rows come in pairs (shared source)"
        self.r = rules
        self.name = name
        self.ly = kdb.Layout()
        self.ly.dbu = 0.001
        self.li = {k: self.ly.layer(*v) for k, v in L.items()}
        self.top = self.ly.create_cell(name)
        self.pins = []          # (name, layer, box)

    # x of column c's diffusion centre
    def xc(self, c):
        return self.r.col_pitch * (c + 0.5)

    def build(self):
        r, t, li = self.r, self.top, self.li
        W = self.ncols * r.col_pitch
        # ---------------- precharge row (PMOS per column in an NWell) ----------------
        # N+ well-tie strip along the bottom of the NWell (LU.a: every PMOS within 20 um of a tie)
        tie_y0 = r.nw_tie + 0.05
        tie_y1 = tie_y0 + r.act_w
        a0 = tie_y1 + 0.03 + r.psd_act_nw + 0.05  # PMOS Activ bottom (pSD.d1 space, pSD.c enclosure)
        act_len = 2 * r.cont_act + 2 * r.cont + 2 * r.cont_gate + r.gate_l
        y_s = a0 + r.cont_act                     # VDD (source) contact bottom
        y_g = y_s + r.cont + r.cont_gate          # PRE_N gate bottom
        y_d = y_g + r.gate_l + r.cont_gate        # drain contact bottom
        x_first, x_last = self.xc(0) - r.act_w / 2, self.xc(self.ncols - 1) + r.act_w / 2
        nw_x0, nw_x1 = -1.0, W + 0.45 + r.nw_act
        nw_y0, nw_y1 = 0.0, a0 + act_len + r.nw_act
        _box(t, li["NWell"], nw_x0, nw_y0, nw_x1, nw_y1)
        _box(t, li["pSD"], -r.psd_gate, a0 - r.psd_act_nw, W + 0.45 + r.psd_gate,
             a0 + act_len + r.psd_act_nw)
        _box(t, li["Activ"], x_first, tie_y0, x_last, tie_y1)
        tyc = (tie_y0 + tie_y1) / 2
        for c in range(self.ncols):
            x = self.xc(c)
            _box(t, li["Cont"], x - r.cont / 2, tyc - r.cont / 2, x + r.cont / 2, tyc + r.cont / 2)
            _box(t, li["Activ"], x - r.act_w / 2, a0, x + r.act_w / 2, a0 + act_len)
            for yc in (y_s, y_d):
                _box(t, li["Cont"], x - r.cont / 2, yc, x + r.cont / 2, yc + r.cont)
            # drain pad + via up to the bitline
            yd = y_d + r.cont / 2
            _box(t, li["Metal1"], x - r.m1_pad_w / 2, yd - r.m1_pad_h / 2, x + r.m1_pad_w / 2, yd + r.m1_pad_h / 2)
            _box(t, li["Via1"], x - r.via1 / 2, yd - r.via1 / 2, x + r.via1 / 2, yd + r.via1 / 2)
        # PRE_N poly across all columns, contact pad at the right end
        px1 = W + 0.45
        _box(t, li["GatPoly"], -r.gate_endcap, y_g, px1, y_g + r.gate_l)
        pyc = y_g + r.gate_l / 2
        _box(t, li["GatPoly"], px1 - r.poly_pad, pyc - r.poly_pad / 2, px1, pyc + r.poly_pad / 2)
        cx = px1 - r.poly_pad / 2
        _box(t, li["Cont"], cx - r.cont / 2, pyc - r.cont / 2, cx + r.cont / 2, pyc + r.cont / 2)
        _box(t, li["Metal1"], cx - 0.15, pyc - 0.155, cx + 0.15, pyc + 0.155)
        self._escape("PRE_N", cx, pyc)
        # VDD: strip over the PMOS sources + strip over the well tie, joined at the left
        ysm = y_s + r.cont / 2
        xr = x_last + 0.0
        vx0 = VDD_M4[0]
        _box(t, li["Metal1"], vx0, tyc - r.m1_line / 2, xr, tyc + r.m1_line / 2)
        _box(t, li["Metal1"], vx0, ysm - r.m1_line / 2, xr, ysm + r.m1_line / 2)
        _box(t, li["Metal1"], -0.70, tyc - r.m1_line / 2, -0.30, ysm + r.m1_line / 2)
        _box(t, li["Metal1"], VDD_M4[0], tyc - r.m1_line / 2, VDD_M4[1], ysm + r.m1_line / 2)
        self._vdd_box = (VDD_M4[0], tyc - r.m1_line / 2, VDD_M4[1], ysm + r.m1_line / 2)
        # ---------------- cell array ----------------
        y = nw_y1 + r.nw_act                      # first cell-pair Activ bottom
        self.wl_y = []
        gnd_strips = []
        npairs = self.nrows // 2
        for p in range(npairs):
            if p % r.tap_every == 0:
                y = self._tap_row(y, gnd_strips)
            g1 = y + r.cont_act + r.cont + r.cont_gate
            s0 = g1 + r.gate_l + r.cont_gate
            g2 = s0 + r.cont + r.cont_gate
            d2 = g2 + r.gate_l + r.cont_gate
            d1 = y + r.cont_act
            # the weight-independent part of a cell pair is one cell, arrayed across the columns
            pc = self._pair_cell()
            t.insert(kdb.DCellInstArray(pc.cell_index(), kdb.DTrans(self.xc(0), y),
                                        kdb.DVector(r.col_pitch, 0), kdb.DVector(0, 0), self.ncols, 1))
            for c in range(self.ncols):
                x = self.xc(c)
                for k, yc in ((0, d1), (1, d2)):
                    m = yc + r.cont / 2
                    if self.bits[2 * p + k][c]:      # the mask program: one Via1 per 1-bit
                        _box(t, li["Via1"], x - r.via1 / 2, m - r.via1 / 2, x + r.via1 / 2, m + r.via1 / 2)
            sm = s0 + r.cont / 2
            gnd_strips.append((sm - r.m1_line / 2, sm + r.m1_line / 2))
            for k, gy in ((0, g1), (1, g2)):
                self._wordline(2 * p + k, gy, W)
            y += r.pair_pitch
        y = self._tap_row(y, gnd_strips) - r.act_space   # closing tap row, top of the array
        y_top = y
        # ground: every source/tap strip joins a vertical M1 bus left of the array
        bx1 = -0.40
        bx0 = bx1 - 0.40
        for (s0_, s1_) in gnd_strips:
            _box(t, li["Metal1"], bx0, s0_, W - r.col_pitch / 2 + r.m1_pad_w / 2, s1_)
        _box(t, li["Metal1"], bx0, gnd_strips[0][0], bx1, gnd_strips[-1][1])
        # bitlines: Metal2 from the precharge drain to the array top, pin at the top
        for c in range(self.ncols):
            x = self.xc(c)
            _box(t, li["Metal2"], x - r.m2_w / 2, y_d + r.cont / 2 - r.m1_pad_h / 2, x + r.m2_w / 2, y_top)
            self._pin(f"BL[{c}]", "Metal2", x - r.m2_w / 2, y_top - BL_PIN_H, x + r.m2_w / 2, y_top)
        # power: via stacks from the Metal1 buses up to the Metal4 straps
        self._stack((bx0, gnd_strips[0][0], bx1, gnd_strips[-1][1]))
        self._stack(self._vdd_box)
        self._pin("VSS", "Metal4", VSS_M4[0], 0.0, VSS_M4[1], y_top)
        self._pin("VDD", "Metal4", VDD_M4[0], 0.0, VDD_M4[1], y_top)
        # wordline / PRE_N stubs to the right edge. The two rows of a cell pair are 0.51 um apart
        # (pairs 1.53 um), the chip's Metal3 tracks 0.42 um: each stub jogs (one Metal3 column for all
        # rows) onto a track, so the pin sits on a routing track once the macro is placed on the
        # track grid (y multiple of 0.42). The lower row of a pair jogs down to the track below, the
        # upper row up to the track above: neighbouring stubs, jogs and pins stay >= 0.22 um apart.
        xj = round((max(x for _, x, _ in self._stubs) + 0.145 + 0.35) / 0.005) * 0.005
        x_edge = xj + 1.00
        self.jog_x1 = xj + 0.40          # Metal3 obstruction up to here, pins free beyond
        for name, cx, yc in self._stubs:
            k = yc / TRACK_Y
            if name.startswith("WL["):
                k = math.floor(k + 1e-9) if int(name[3:-1]) % 2 == 0 else math.ceil(k - 1e-9)
            else:
                k = round(k)
            yt = round(k * TRACK_Y, 3)
            _box(t, li["Metal3"], cx - 0.145, yc - 0.10, xj + 0.10, yc + 0.10)
            _box(t, li["Metal3"], xj - 0.10, min(yc, yt) - 0.10, xj + 0.10, max(yc, yt) + 0.10)
            self._pin(name, "Metal3", xj - 0.10, yt - 0.10, x_edge, yt + 0.10)
        self.array_x1 = W
        self.width = x_edge - (VDD_M4[0] - 0.20)
        self.height = y_top
        self.bbox = (VDD_M4[0] - 0.20, 0.0, x_edge, y_top)
        _box(t, li["prBoundary"], *self.bbox)
        return self

    def _escape(self, name, cx, yc):
        """Via1 + Metal2 landing + Via2 on a Metal1 contact pad; the Metal3 stub is drawn in build()"""
        t, li = self.top, self.li
        _box(t, li["Via1"], cx - 0.095, yc - 0.095, cx + 0.095, yc + 0.095)
        _box(t, li["Metal2"], cx - 0.10, yc - 0.145, cx + 0.10, yc + 0.145)
        _box(t, li["Via2"], cx - 0.095, yc - 0.095, cx + 0.095, yc + 0.095)
        if not hasattr(self, "_stubs"):
            self._stubs = []
        self._stubs.append((name, cx, yc))

    def _stack(self, box, pitch=0.60):
        """Metal2/Metal3 plates on a Metal1 bus with Via1/Via2/Via3 columns up to Metal4"""
        t, li = self.top, self.li
        x0, y0, x1, y1 = box
        for lay in ("Metal2", "Metal3"):
            _box(t, li[lay], x0, y0, x1, y1)
        nx = max(1, int((x1 - x0 - 0.10) // 0.45))
        ny = max(1, int((y1 - y0 - 0.10) // pitch))
        g = lambda v: round(v / 0.005) * 0.005          # via centres on the 5 nm grid
        xs = [g(x0 + (x1 - x0) * (i + 0.5) / nx) for i in range(nx)]
        ys = [g(y0 + (y1 - y0) * (j + 0.5) / ny) for j in range(ny)]
        for v in ("Via1", "Via2", "Via3"):
            for x in xs:
                for y in ys:
                    _box(t, li[v], x - 0.095, y - 0.095, x + 0.095, y + 0.095)

    def _pair_cell(self):
        if getattr(self, "_pc", None) is None:
            r, li = self.r, self.li
            pc = self.ly.create_cell(self.name + "_pair")
            d1 = r.cont_act
            s0 = d1 + 2 * r.cont + 2 * r.cont_gate + r.gate_l - r.cont        # = g1 + gate + space
            s0 = r.cont_act + r.cont + r.cont_gate + r.gate_l + r.cont_gate
            d2 = s0 + r.cont + r.cont_gate + r.gate_l + r.cont_gate
            _box(pc, li["Activ"], -r.act_w / 2, 0, r.act_w / 2, r.pair_h)
            for yc in (d1, s0, d2):
                _box(pc, li["Cont"], -r.cont / 2, yc, r.cont / 2, yc + r.cont)
            for yc in (d1, d2):
                m = yc + r.cont / 2
                _box(pc, li["Metal1"], -r.m1_pad_w / 2, m - r.m1_pad_h / 2, r.m1_pad_w / 2, m + r.m1_pad_h / 2)
            self._pc = pc
        return self._pc

    def _wordline(self, row, gy, W):
        r, t, li = self.r, self.top, self.li
        x1 = W + 0.25 + r.poly_pad
        _box(t, li["GatPoly"], -r.gate_endcap, gy, x1, gy + r.gate_l)
        yc = gy + r.gate_l / 2
        # contact pads alternate between two x positions so neighbouring rows' pads clear
        cx = x1 - r.poly_pad / 2 + (0.0 if row % 2 == 0 else 0.45)
        _box(t, li["GatPoly"], cx - r.poly_pad / 2, yc - r.poly_pad / 2, cx + r.poly_pad / 2, yc + r.poly_pad / 2)
        if row % 2:
            _box(t, li["GatPoly"], x1 - 0.01, gy, cx, gy + r.gate_l)
        _box(t, li["Cont"], cx - r.cont / 2, yc - r.cont / 2, cx + r.cont / 2, yc + r.cont / 2)
        _box(t, li["Metal1"], cx - 0.15, yc - 0.155, cx + 0.15, yc + 0.155)
        self._escape(f"WL[{row}]", cx, yc)
        self.wl_x1 = cx + r.poly_pad / 2
        self.wl_y.append(yc)

    def _tap_row(self, y, gnd_strips):
        """P+ substrate tie strip across the array (latch-up), tied to VSS."""
        r, t, li = self.r, self.top, self.li
        W = self.ncols * r.col_pitch
        x0, x1 = self.xc(0) - r.act_w / 2, self.xc(self.ncols - 1) + r.act_w / 2
        _box(t, li["Activ"], x0, y, x1, y + r.act_w)
        _box(t, li["pSD"], x0 - r.psd_act_pw - 0.05, y - r.psd_act_pw, x1 + r.psd_act_pw + 0.05,
             y + r.act_w + r.psd_act_pw)
        yc = y + r.act_w / 2
        for c in range(self.ncols):
            x = self.xc(c)
            _box(t, li["Cont"], x - r.cont / 2, yc - r.cont / 2, x + r.cont / 2, yc + r.cont / 2)
        gnd_strips.append((yc - r.m1_line / 2, yc + r.m1_line / 2))
        return y + r.tap_h

    def _pin(self, name, layer, x0, y0, x1, y1):
        t, li = self.top, self.li
        _box(t, li[layer], x0, y0, x1, y1)
        _box(t, li[layer + "_pin"], x0, y0, x1, y1)
        t.shapes(li[layer.split("_")[0] + "_text"]).insert(kdb.DText(name, kdb.DTrans((x0 + x1) / 2, (y0 + y1) / 2)))
        self.pins.append((name, layer, (x0, y0, x1, y1)))

    def write(self, path):
        self.ly.write(path)
        return path

    def area_um2(self):
        b = self.bbox
        return (b[2] - b[0]) * (b[3] - b[1])
