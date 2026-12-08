"""Parts of a hardwire board: footprints (pads in mm, KiCad conventions: y grows downwards, pin 1
first) and schematic symbols (pins on the left/right of a box).

Footprints are generated here from package dimensions instead of taken from a library, so the
board compiler needs nothing but KiCad itself. They follow the manufacturers' recommended land
patterns as far as published; check them against the datasheet of the part you actually buy
before ordering boards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Pad:
    num: str
    x: float
    y: float
    w: float
    h: float
    shape: str = "roundrect"      # roundrect | rect | circle | oval
    kind: str = "smd"             # smd | thru_hole | np_thru_hole
    drill: Optional[Tuple[float, float]] = None
    paste: bool = True


@dataclass
class Footprint:
    name: str
    pads: List[Pad]
    body: Tuple[float, float]      # body outline (w, h) centred on the origin
    pin1_mark: bool = True
    ref_y: float = None


@dataclass
class Part:
    ref: str                       # reference prefix: U, C, R, ...
    value: str
    footprint: Footprint
    pins: List[Tuple[str, str]]    # (pad number, pin name); several pads may share a name
    mpn: str = ""
    desc: str = ""
    nets: dict = field(default_factory=dict)   # pad number -> net (filled by the design)


# ------------------------------------------------------------------ footprint generators
def qfn(n: int, pitch: float, body: float, pad_l: float, pad_w: float, ep: float, toe: float = 0.0,
        name: str = None) -> Footprint:
    """n pins, n/4 per side, pin 1 at the top of the left side, counter-clockwise; exposed pad n+1"""
    per = n // 4
    c = body / 2 - pad_l / 2 + 0.25 + toe        # pad centre distance from the body centre
    span = (per - 1) * pitch
    pads = []
    for i in range(per):
        t = -span / 2 + i * pitch
        pads.append(Pad(str(1 + i), -c, t, pad_l, pad_w))                       # left, top->bottom
        pads.append(Pad(str(1 + per + i), t, c, pad_w, pad_l))                  # bottom, left->right
        pads.append(Pad(str(1 + 2 * per + i), c, -t, pad_l, pad_w))             # right, bottom->top
        pads.append(Pad(str(1 + 3 * per + i), -t, -c, pad_w, pad_l))            # top, right->left
    pads.sort(key=lambda p: int(p.num))
    pads.append(Pad(str(n + 1), 0, 0, ep, ep, shape="rect", paste=False))
    return Footprint(name or f"QFN-{n}_{body:g}x{body:g}mm_P{pitch:g}mm", pads, (body, body))


def soic8() -> Footprint:
    pads = []
    for i in range(4):
        y = -1.905 + 1.27 * i
        pads.append(Pad(str(1 + i), -2.7, y, 1.55, 0.6))
        pads.append(Pad(str(8 - i), 2.7, y, 1.55, 0.6))
    pads.sort(key=lambda p: int(p.num))
    return Footprint("SOIC-8_3.9x4.9mm_P1.27mm", pads, (3.9, 4.9))


def sot23_5() -> Footprint:
    pads = [Pad("1", -0.95, 1.3, 0.6, 1.1), Pad("2", 0.0, 1.3, 0.6, 1.1), Pad("3", 0.95, 1.3, 0.6, 1.1),
            Pad("4", 0.95, -1.3, 0.6, 1.1), Pad("5", -0.95, -1.3, 0.6, 1.1)]
    return Footprint("SOT-23-5", pads, (1.6, 2.9))


def chip2(size: str) -> Footprint:
    d = {"0402": (0.48, 0.56, 0.62, (1.0, 0.5)), "0603": (0.775, 0.9, 0.95, (1.6, 0.8)),
         "0805": (0.95, 1.0, 1.45, (2.0, 1.25)), "1206": (1.45, 1.15, 1.8, (3.2, 1.6))}[size]
    off, w, h, body = d
    return Footprint(f"{size}", [Pad("1", -off, 0, w, h), Pad("2", off, 0, w, h)], body, pin1_mark=False)


def ind4020() -> Footprint:
    return Footprint("L_4.0x4.0mm", [Pad("1", -1.45, 0, 1.3, 3.6), Pad("2", 1.45, 0, 1.3, 3.6)], (4.0, 4.0),
                     pin1_mark=False)


def smd3225_4() -> Footprint:
    """3.2 x 2.5 mm four-pad crystal / oscillator; pins counter-clockwise from bottom left"""
    return Footprint("3225_4pad", [Pad("1", -1.1, 0.85, 1.4, 1.2), Pad("2", 1.1, 0.85, 1.4, 1.2),
                                   Pad("3", 1.1, -0.85, 1.4, 1.2), Pad("4", -1.1, -0.85, 1.4, 1.2)], (3.2, 2.5))


def usb_c_16() -> Footprint:
    """USB 2.0 type-C receptacle, 16 signal pads (HRO TYPE-C-31-M-12 land pattern)"""
    y = -4.045
    sig = [("A1", -3.25, 0.6), ("A4", -2.45, 0.6), ("B8", -1.75, 0.3), ("A5", -1.25, 0.3), ("B7", -0.75, 0.3),
           ("A6", -0.25, 0.3), ("A7", 0.25, 0.3), ("B6", 0.75, 0.3), ("A8", 1.25, 0.3), ("B5", 1.75, 0.3),
           ("B4", 2.45, 0.6), ("B1", 3.25, 0.6)]
    pads = [Pad(n, x, y, w, 1.45, shape="rect") for n, x, w in sig]
    for sx in (-1, 1):
        pads.append(Pad("S1", sx * 4.32, -3.475, 1.0, 2.1, shape="oval", kind="thru_hole", drill=(0.6, 1.7)))
        pads.append(Pad("S1", sx * 4.32, 0.705, 1.0, 1.6, shape="oval", kind="thru_hole", drill=(0.6, 1.2)))
        pads.append(Pad("", sx * 2.89, -2.6, 0.65, 0.65, shape="circle", kind="np_thru_hole", drill=(0.65, 0.65)))
    return Footprint("USB_C_Receptacle_16P", pads, (8.94, 7.3), pin1_mark=False, ref_y=2.5)


def header(rows: int, cols: int) -> Footprint:
    pads = []
    for r in range(rows):
        for c in range(cols):
            n = r * cols + c + 1 if cols > 1 else r + 1
            n = c * rows + r + 1 if cols == 2 else n
            pads.append(Pad(str(n), c * 2.54, r * 2.54, 1.7, 1.7, shape="rect" if n == 1 else "circle",
                            kind="thru_hole", drill=(1.0, 1.0)))
    # pin numbering for 2-column headers: odd on the left, even on the right
    if cols == 2:
        for i, p in enumerate(sorted(pads, key=lambda p: (p.y, p.x))):
            p.num = str(i + 1)
            p.shape = "rect" if i == 0 else "circle"
    ox, oy = (cols - 1) * 1.27, (rows - 1) * 1.27
    for p in pads:
        p.x -= ox
        p.y -= oy
    return Footprint(f"PinHeader_{cols}x{rows:02d}_P2.54mm", pads, (cols * 2.54, rows * 2.54))


def button() -> Footprint:
    return Footprint("SW_SMD_4.2x3.2mm", [Pad("1", -2.2, 0, 1.0, 1.2), Pad("2", 2.2, 0, 1.0, 1.2)], (4.2, 3.2),
                     pin1_mark=False)


def hole() -> Footprint:
    return Footprint("MountingHole_3.2mm_M3", [Pad("", 0, 0, 3.2, 3.2, shape="circle", kind="np_thru_hole",
                                                   drill=(3.2, 3.2))], (6.0, 6.0), pin1_mark=False)


# ------------------------------------------------------------------ parts
RP2040_PINS = {1: "IOVDD", 2: "GPIO0", 3: "GPIO1", 4: "GPIO2", 5: "GPIO3", 6: "GPIO4", 7: "GPIO5", 8: "GPIO6",
               9: "GPIO7", 10: "IOVDD", 11: "GPIO8", 12: "GPIO9", 13: "GPIO10", 14: "GPIO11", 15: "GPIO12",
               16: "GPIO13", 17: "GPIO14", 18: "GPIO15", 19: "TESTEN", 20: "XIN", 21: "XOUT", 22: "IOVDD",
               23: "DVDD", 24: "SWCLK", 25: "SWDIO", 26: "RUN", 27: "GPIO16", 28: "GPIO17", 29: "GPIO18",
               30: "GPIO19", 31: "GPIO20", 32: "GPIO21", 33: "IOVDD", 34: "GPIO22", 35: "GPIO23", 36: "GPIO24",
               37: "GPIO25", 38: "GPIO26", 39: "GPIO27", 40: "GPIO28", 41: "GPIO29", 42: "IOVDD", 43: "ADC_AVDD",
               44: "VREG_IN", 45: "VREG_VOUT", 46: "USB_DM", 47: "USB_DP", 48: "USB_VDD", 49: "IOVDD", 50: "DVDD",
               51: "QSPI_SD3", 52: "QSPI_SCLK", 53: "QSPI_SD0", 54: "QSPI_SD2", 55: "QSPI_SD1", 56: "QSPI_SS",
               57: "GND"}


def rp2040() -> Part:
    return Part("U", "RP2040", qfn(56, 0.4, 7.0, 0.875, 0.2, 3.2, toe=0.125, name="QFN-56_7x7mm_P0.4mm"),
                [(str(k), v) for k, v in RP2040_PINS.items()], "RP2040",
                "host bridge and board controller: USB to SPI, chip reset, power-good")


PICO_PINS = ["GP0", "GP1", "GND", "GP2", "GP3", "GP4", "GP5", "GND", "GP6", "GP7", "GP8", "GP9", "GND", "GP10",
             "GP11", "GP12", "GP13", "GND", "GP14", "GP15", "GP16", "GP17", "GND", "GP18", "GP19", "GP20", "GP21",
             "GND", "GP22", "RUN", "GP26", "GP27", "AGND", "GP28", "ADC_VREF", "3V3", "3V3_EN", "GND", "VSYS", "VBUS"]


def pico_module() -> Part:
    """Raspberry Pi Pico soldered down by its castellated edge (21 x 51 mm, 2.54 mm pitch): the host
    bridge of the big boards. Same RP2040 and firmware as the small boards, with its own flash,
    crystal and USB; its 2.54 mm edge pads are far easier to route out than a 0.4 mm QFN."""
    pads = []
    for k in range(20):
        pads.append(Pad(str(k + 1), -8.89, -24.13 + 2.54 * k, 3.2, 1.6, shape="rect"))
        pads.append(Pad(str(40 - k), 8.89, -24.13 + 2.54 * k, 3.2, 1.6, shape="rect"))
    return Part("U", "Pico", Footprint("RPi_Pico_SMD_castellated", pads, (21.0, 51.0)),
                [(str(k + 1), nm) for k, nm in enumerate(PICO_PINS)], "SC0915",
                "Raspberry Pi Pico (RP2040 module): host bridge, USB to SPI")


def flash() -> Part:
    return Part("U", "W25Q16JV", soic8(), [("1", "CS_N"), ("2", "DO"), ("3", "WP_N"), ("4", "GND"), ("5", "DI"),
                                           ("6", "CLK"), ("7", "HOLD_N"), ("8", "VCC")],
                "W25Q16JVSNIQ", "16 Mbit QSPI flash: RP2040 firmware")


def ldo(v: str) -> Part:
    return Part("U", f"AP2112K-{v}", sot23_5(), [("1", "VIN"), ("2", "GND"), ("3", "EN"), ("4", "NC"), ("5", "VOUT")],
                f"AP2112K-{v}TRG1", f"{v} V 600 mA LDO")


def buck() -> Part:
    return Part("U", "TLV62569", sot23_5(), [("1", "EN"), ("2", "GND"), ("3", "SW"), ("4", "VIN"), ("5", "FB")],
                "TLV62569DBVR", "2 A step-down converter, core supply")


def crystal() -> Part:
    return Part("Y", "12MHz", smd3225_4(), [("1", "X1"), ("2", "GND"), ("3", "X2"), ("4", "GND")],
                "ABM8-12.000MHZ-B2-T", "12 MHz crystal for the RP2040")


def oscillator(mhz: float) -> Part:
    return Part("X", f"{mhz:g}MHz", smd3225_4(), [("1", "OE"), ("2", "GND"), ("3", "OUT"), ("4", "VDD")],
                f"SiT8008BI-12-33E-{mhz:g}.000000", f"{mhz:g} MHz 3.3 V CMOS oscillator, chip clock")


def usb_c() -> Part:
    pins = [("A1", "GND"), ("B12", "GND"), ("A4", "VBUS"), ("B9", "VBUS"), ("B8", "SBU2"), ("A5", "CC1"),
            ("B7", "DN2"), ("A6", "DP1"), ("A7", "DN1"), ("B6", "DP2"), ("A8", "SBU1"), ("B5", "CC2"),
            ("B4", "VBUS"), ("A9", "VBUS"), ("B1", "GND"), ("A12", "GND"), ("S1", "SHIELD")]
    fp = usb_c_16()
    # the shared pads carry both names (A1/B12 etc.); the footprint keeps one number per pad
    return Part("J", "USB-C", fp, [(n, s) for n, s in pins if n in {p.num for p in fp.pads}],
                "TYPE-C-31-M-12", "USB 2.0 type-C receptacle: power and host link")


def cap(v: str, size="0402") -> Part:
    return Part("C", v, chip2(size), [("1", "1"), ("2", "2")], desc=f"capacitor {v} {size}")


def res(v: str, size="0402") -> Part:
    return Part("R", v, chip2(size), [("1", "1"), ("2", "2")], desc=f"resistor {v} {size}")


def led() -> Part:
    return Part("D", "LED", chip2("0603"), [("1", "K"), ("2", "A")], "LTST-C191KGKT", "green LED")


def inductor(v: str) -> Part:
    return Part("L", v, ind4020(), [("1", "1"), ("2", "2")], "XGL4020-222MEC", f"{v} power inductor")


def push() -> Part:
    return Part("SW", "button", button(), [("1", "1"), ("2", "2")], "TS-1187A-B-A-B", "push button")


def pin_header(n: int, cols: int = 1, name="header") -> Part:
    rows = n // cols
    return Part("J", name, header(rows, cols), [(str(i + 1), str(i + 1)) for i in range(n)], "", f"{cols}x{rows} pin header")


def mounting_hole() -> Part:
    return Part("H", "M3", hole(), [], "", "mounting hole")


def hardwire_chip(pads, package_pins: int, name: str = "hardwire") -> Part:
    """the die in a QFN package: package pins follow the pad ring counter-clockwise, so bond wires
    do not cross (left side top->bottom = west pads top->bottom, then south, east, north)."""
    per = package_pins // 4
    order = []
    for side, rev in (("west", True), ("south", False), ("east", False), ("north", True)):
        sp = [p for p in pads if p[0] == side]
        sp = sp[::-1] if rev else sp
        if len(sp) > per:
            raise ValueError(f"{len(sp)} pads on the {side} side do not fit a {package_pins}-pin package")
        lead = (per - len(sp)) // 2
        order += [None] * lead + sp + [None] * (per - len(sp) - lead)
    pins = []
    for i, p in enumerate(order):
        pins.append((str(i + 1), "NC" if p is None else p[3].upper() if p[3] in ("vdd", "vss", "iovdd", "iovss") else p[3]))
    pins.append((str(package_pins + 1), "VSS"))     # exposed pad: substrate / ground
    body = {32: 5.0, 40: 6.0, 48: 7.0, 64: 9.0}[package_pins]
    ep = {32: 3.3, 40: 4.3, 48: 5.0, 64: 7.0}[package_pins]
    fp = qfn(package_pins, 0.5, body, 0.8, 0.25, ep, name=f"QFN-{package_pins}_{body:g}x{body:g}mm_P0.5mm")
    return Part("U", name, fp, pins, "", "hardwire LLM die (IHP SG13G2) in a QFN package")


def package_for(pads, die_mm: float) -> int:
    """smallest QFN whose sides take the busiest pad-ring side and whose paddle takes the die"""
    per = max(sum(1 for p in pads if p[0] == s) for s in ("west", "north", "east", "south"))
    for n, ep in ((32, 3.3), (40, 4.3), (48, 5.0), (64, 7.0)):
        if n // 4 >= per and ep >= die_mm + 0.3:
            return n
    raise ValueError(f"no QFN package for a {die_mm:.1f} mm die with {per} pads per side (needs a BGA)")


# ------------------------------------------------------------------ big dies (BGA) and their power
JEDEC_ROWS = [c for c in "ABCDEFGHJKLMNPRTUVWY"]


def ball_row(i: int) -> str:
    """JEDEC row names: A..Y without I O Q S X Z, then AA, AB, ..."""
    n = len(JEDEC_ROWS)
    return JEDEC_ROWS[i] if i < n else JEDEC_ROWS[i // n - 1] + JEDEC_ROWS[i % n]


def bga(n: int, pitch: float, balls: dict, ball_d: float = 0.5, name: str = None) -> Footprint:
    """n x n grid; balls maps (row, col) -> True for populated positions; pad names A1, B3, ..."""
    off = (n - 1) * pitch / 2
    pads = [Pad(f"{ball_row(r)}{c + 1}", -off + c * pitch, -off + r * pitch, ball_d, ball_d, shape="circle")
            for (r, c) in sorted(balls)]
    fp = Footprint(name or f"BGA-{len(pads)}_{n}x{n}_P{pitch:g}mm", pads, (n * pitch + 0.0, n * pitch + 0.0))
    fp.pitch = pitch
    return fp


def big_chip(lanes: int = 64, n: int = 35, pitch: float = 1.0, core_block: int = 17, name: str = "hardwire") -> Part:
    """a large hardwire die in a flip-chip BGA (35 x 35 mm, 1 mm pitch by default). Ball map:
      west, outer two columns : link in  (rx: d0.., strobe, valid, ..d[L-1])
      east, outer two columns : link out (tx), same rows, so a chip's link out lines up with the
                                next chip's link in (straight across, or mirrored on reversed rows)
      north, outer two rows   : host port, clock, reset, I/O supply
      third ring              : ground (shield around the core)
      centre block            : core supply / ground checkerboard (one ball per 2 x 2 dogbone via)
    """
    sig = [f"d{i}" for i in range(lanes // 2)] + ["strobe", "valid"] + [f"d{i}" for i in range(lanes // 2, lanes)]
    rows = list(range(1, n - 1))                     # rows 2..n-1 (corners stay ground)
    if len(sig) > 2 * len(rows):
        raise ValueError(f"{lanes} lanes do not fit two columns of a {n} x {n} BGA")
    balls, names = {}, {}

    def put(r, c, nm):
        balls[(r, c)] = True
        names[(r, c)] = nm
    for i, s in enumerate(sig):
        col = 0 if i < len(rows) else 1
        r = rows[i % len(rows)]
        put(r, col, "rx_" + s)
        put(r, n - 1 - col, "tx_" + s)
    host = ["clk", "IOVSS", "rst_n", "IOVDD", "sck", "IOVSS", "cs_n", "IOVDD", "mosi", "IOVSS", "miso", "IOVDD", "irq",
            "IOVSS"]
    c0 = (n - len(host)) // 2
    for k in range(2, n - 2):                        # north rows 1-2, south rows n-1..n
        nm = host[k - c0] if 0 <= k - c0 < len(host) else ("IOVDD" if k % 4 == 0 else "IOVSS")
        put(0, k, nm)
        put(1, k, "IOVDD" if k % 2 else "IOVSS")
        put(n - 1, k, "IOVDD" if k % 4 == 0 else "VSS")
        put(n - 2, k, "VSS")
    for r in (0, 1, n - 2, n - 1):                   # corners
        for c in (0, 1, n - 2, n - 1):
            if (r, c) not in names:
                put(r, c, "VSS")
    for k in range(2, n - 2):                        # ground ring
        for (r, c) in ((2, k), (n - 3, k), (k, 2), (k, n - 3)):
            put(r, c, "VSS")
    b0 = (n - core_block) // 2
    for r in range(b0, b0 + core_block):
        for c in range(b0, b0 + core_block):
            put(r, c, "VDD" if (r + c) % 2 == 0 else "VSS")
    fp = bga(n, pitch, balls, name=f"FCBGA-{len(balls)}_{n}x{n}mm_P{pitch:g}mm")
    pins = []
    for (r, c), nm in sorted(names.items()):
        pins.append((f"{ball_row(r)}{c + 1}", nm))
    return Part("U", name, fp, pins, "", f"hardwire LLM die in a {n} x {n} mm flip-chip BGA")


def pol_module(amps: int = 20) -> Part:
    """12 V -> core voltage point-of-load module (OKL-T/20-W12 class: 20 A, trim-set output, remote
    sense). Land pattern is a generic SMT module outline: use the exact one of the module you buy."""
    pads = [Pad("1", -15.0, -4.5, 2.5, 2.5, shape="rect"), Pad("2", -15.0, 0.0, 2.5, 3.5, shape="rect"),
            Pad("3", -15.0, 4.5, 2.5, 2.5, shape="rect"),
            Pad("4", 15.0, -4.5, 2.5, 3.5, shape="rect"), Pad("5", 15.0, 0.0, 2.5, 2.5, shape="rect"),
            Pad("6", 15.0, 4.5, 2.5, 2.5, shape="rect"), Pad("7", 11.0, 4.5, 2.5, 2.5, shape="rect")]
    return Part("U", f"POL-{amps}A", Footprint("POL_SMT_33x13.5mm", pads, (33.0, 13.5)),
                [("1", "ON_OFF"), ("2", "VIN"), ("3", "GND"), ("4", "VOUT"), ("5", "GND"), ("6", "TRIM"),
                 ("7", "SENSE")], f"OKL-T/{amps}-W12N-C", f"{amps} A point-of-load module, 12 V in, core supply")


def sip3() -> Footprint:
    return Footprint("SIP-3_P2.54mm", [Pad(str(i + 1), (i - 1) * 2.54, 0, 1.7, 1.7, shape="rect" if i == 0 else "circle",
                                           kind="thru_hole", drill=(1.0, 1.0)) for i in range(3)], (11.5, 4.0))


def r78(v: str = "3.3") -> Part:
    return Part("U", f"R-78E{v}-1.0", sip3(), [("1", "VIN"), ("2", "GND"), ("3", "VOUT")], f"R-78E{v}-1.0",
                f"{v} V 1 A switching regulator module (SIP-3), from 12 V")


def eps12v() -> Part:
    """EPS12V 2 x 4 power input (Molex Mini-Fit Jr 5566-08A): pins 1-4 ground, 5-8 +12 V"""
    pads = []
    for i in range(4):
        pads.append(Pad(str(i + 1), (i - 1.5) * 4.2, 2.1, 2.7, 2.7, shape="rect" if i == 0 else "circle",
                        kind="thru_hole", drill=(1.4, 1.4)))
        pads.append(Pad(str(i + 5), (i - 1.5) * 4.2, -2.1, 2.7, 2.7, shape="circle", kind="thru_hole", drill=(1.4, 1.4)))
    pads.sort(key=lambda p: int(p.num))
    return Part("J", "EPS12V", Footprint("Molex_MiniFit-Jr_2x04_P4.2mm", pads, (17.8, 9.6)),
                [(str(i), "GND" if i <= 4 else "+12V") for i in range(1, 9)], "5566-08A", "12 V input (EPS 8-pin)")


def soic16() -> Footprint:
    pads = []
    for i in range(8):
        y = -4.445 + 1.27 * i
        pads.append(Pad(str(1 + i), -2.7, y, 1.55, 0.6))
        pads.append(Pad(str(16 - i), 2.7, y, 1.55, 0.6))
    pads.sort(key=lambda p: int(p.num))
    return Footprint("SOIC-16_3.9x9.9mm_P1.27mm", pads, (3.9, 9.9))


def hc595() -> Part:
    return Part("U", "74HC595", soic16(), [("1", "QB"), ("2", "QC"), ("3", "QD"), ("4", "QE"), ("5", "QF"),
                                           ("6", "QG"), ("7", "QH"), ("8", "GND"), ("9", "QH_S"), ("10", "SRCLR_N"),
                                           ("11", "SRCLK"), ("12", "RCLK"), ("13", "OE_N"), ("14", "SER"),
                                           ("15", "QA"), ("16", "VCC")], "SN74HC595DR",
                "8-bit shift register: chip selects for 8 dies")
