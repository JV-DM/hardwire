"""The board's circuit: which parts, and which pins share a net.

One board carries N hardwire dies in a daisy chain, everything they need to run, and a host bridge:

  USB-C (5 V, USB 2.0) -> RP2040 (USB device; SPI master to every die; per-die chip select and
  done interrupt; shared reset) -> die 0 -link-> die 1 -link-> ... die N-1
  5 V -> 3.3 V LDO (I/O, RP2040, oscillators) and step-down converters for the 1.2 V core
  one 3.3 V CMOS oscillator per die (the link tolerates any phase and a few hundred ppm)
  link in / link out headers, so boards chain into longer pipelines; SWD header; status LED

RP2040 pins: GPIO2 SCK, GPIO3 MOSI, GPIO4 MISO, GPIO5 chip reset, GPIO6+k chip select of die k,
GPIO14+k done interrupt of die k (k < 8), GPIO25 LED. The firmware in hardwire/board/firmware
uses exactly these.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

from . import parts as PT

CS_BASE, IRQ_BASE = 6, 14
MAX_DIES = 8


@dataclass
class Board:
    name: str
    parts: List[PT.Part] = field(default_factory=list)
    groups: Dict[str, List[int]] = field(default_factory=dict)    # placement groups (part indices)
    anchors: Dict[int, tuple] = field(default_factory=dict)       # part -> (anchor part, anchor pad)
    spec: dict = field(default_factory=dict)

    def add(self, part: PT.Part, nets: Dict[str, str], group: str = None, anchor=None) -> int:
        names = {n for n, _ in part.pins}
        pads = {p.num for p in part.footprint.pads if p.num}
        for k in nets:
            assert k in pads, (part.value, k)
        part.nets = dict(nets)
        self.parts.append(part)
        i = len(self.parts) - 1
        if group:
            self.groups.setdefault(group, []).append(i)
        if anchor:
            self.anchors[i] = anchor
        return i

    def nets(self) -> List[str]:
        s = set()
        for p in self.parts:
            s.update(v for v in p.nets.values() if v)
        return sorted(s)

    def assign_refs(self):
        cnt = {}
        for p in self.parts:
            cnt[p.ref] = cnt.get(p.ref, 0) + 1
            p.refdes = f"{p.ref}{cnt[p.ref]}"


def build(spec: dict) -> Board:
    """spec: name, dies, pads (chiptop.pad_list), die_mm, clock_mhz, core_amps_per_die, lanes"""
    n = spec["dies"]
    if not 1 <= n <= MAX_DIES:
        raise ValueError(f"1..{MAX_DIES} dies per board (got {n}); chain boards with the link headers")
    lanes = spec.get("lanes", 4)
    B = Board(spec.get("name", "hardwire"), spec=dict(spec))
    # ---------------- power entry
    usb = B.add(PT.usb_c(), {"A1": "GND", "B1": "GND", "A4": "+5V", "B4": "+5V", "A5": "CC1", "B5": "CC2",
                             "A6": "USB_DP_C", "B6": "USB_DP_C", "A7": "USB_DM_C", "B7": "USB_DM_C",
                             "S1": "GND"}, "power")
    B.add(PT.res("5.1k"), {"1": "CC1", "2": "GND"}, "power", (usb, "A5"))
    B.add(PT.res("5.1k"), {"1": "CC2", "2": "GND"}, "power", (usb, "B5"))
    B.add(PT.cap("10uF", "0805"), {"1": "+5V", "2": "GND"}, "power", (usb, "A4"))
    ldo = B.add(PT.ldo("3.3"), {"1": "+5V", "2": "GND", "3": "+5V", "5": "+3V3"}, "power")
    B.add(PT.cap("1uF"), {"1": "+5V", "2": "GND"}, "power", (ldo, "1"))
    B.add(PT.cap("10uF", "0805"), {"1": "+3V3", "2": "GND"}, "power", (ldo, "5"))
    amps = n * spec.get("core_amps_per_die", 0.2)
    nbuck = max(1, math.ceil(amps / 1.5))
    for b in range(nbuck):
        u = B.add(PT.buck(), {"1": "+5V", "2": "GND", "3": f"SW{b}", "4": "+5V", "5": f"FB{b}"}, "power")
        B.add(PT.cap("10uF", "0805"), {"1": "+5V", "2": "GND"}, "power", (u, "4"))
        B.add(PT.inductor("2.2uH"), {"1": f"SW{b}", "2": "+1V2"}, "power", (u, "3"))
        B.add(PT.cap("22uF", "0805"), {"1": "+1V2", "2": "GND"}, "power", (u, "5"))
        B.add(PT.cap("22uF", "0805"), {"1": "+1V2", "2": "GND"}, "power", (u, "5"))
        # Vout = 0.6 V * (1 + R1 / R2) = 1.2 V
        B.add(PT.res("100k"), {"1": "+1V2", "2": f"FB{b}"}, "power", (u, "5"))
        B.add(PT.res("100k"), {"1": f"FB{b}", "2": "GND"}, "power", (u, "5"))
    # ---------------- host bridge: RP2040 + flash + crystal
    g = {"GPIO2": "SCK", "GPIO3": "MOSI", "GPIO4": "MISO", "GPIO5": "CHIP_RST_N", "GPIO25": "LED"}
    for k in range(n):
        g[f"GPIO{CS_BASE + k}"] = f"CS{k}_N"
        g[f"GPIO{IRQ_BASE + k}"] = f"IRQ{k}"
    mcu_nets = {}
    for num, name in PT.RP2040_PINS.items():
        net = {"IOVDD": "+3V3", "USB_VDD": "+3V3", "ADC_AVDD": "+3V3", "VREG_IN": "+3V3", "DVDD": "+1V1",
               "VREG_VOUT": "+1V1", "GND": "GND", "TESTEN": "GND", "XIN": "XIN", "XOUT": "XOUT_R", "RUN": "RUN",
               "SWCLK": "SWCLK", "SWDIO": "SWDIO", "USB_DM": "USB_DM", "USB_DP": "USB_DP",
               "QSPI_SS": "QSPI_SS", "QSPI_SCLK": "QSPI_SCLK", "QSPI_SD0": "QSPI_SD0", "QSPI_SD1": "QSPI_SD1",
               "QSPI_SD2": "QSPI_SD2", "QSPI_SD3": "QSPI_SD3"}.get(name, g.get(name))
        if net:
            mcu_nets[str(num)] = net
    mcu = B.add(PT.rp2040(), mcu_nets, "mcu")
    for num, name in PT.RP2040_PINS.items():
        if name in ("IOVDD", "USB_VDD", "ADC_AVDD", "VREG_IN"):
            B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, "mcu", (mcu, str(num)))
        if name in ("DVDD",):
            B.add(PT.cap("100nF"), {"1": "+1V1", "2": "GND"}, "mcu", (mcu, str(num)))
    B.add(PT.cap("1uF"), {"1": "+1V1", "2": "GND"}, "mcu", (mcu, "45"))
    B.add(PT.cap("10uF", "0603"), {"1": "+3V3", "2": "GND"}, "mcu", (mcu, "44"))
    B.add(PT.res("27"), {"1": "USB_DP", "2": "USB_DP_C"}, "mcu", (mcu, "47"))
    B.add(PT.res("27"), {"1": "USB_DM", "2": "USB_DM_C"}, "mcu", (mcu, "46"))
    B.add(PT.res("10k"), {"1": "+3V3", "2": "RUN"}, "mcu", (mcu, "26"))
    B.add(PT.push(), {"1": "RUN", "2": "GND"}, "mcu", (mcu, "26"))                       # reset
    fl = B.add(PT.flash(), {"1": "QSPI_SS", "2": "QSPI_SD1", "3": "QSPI_SD2", "4": "GND", "5": "QSPI_SD0",
                            "6": "QSPI_SCLK", "7": "QSPI_SD3", "8": "+3V3"}, "mcu")
    B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, "mcu", (fl, "8"))
    B.add(PT.res("10k"), {"1": "+3V3", "2": "QSPI_SS"}, "mcu", (fl, "1"))
    B.add(PT.res("1k"), {"1": "QSPI_SS", "2": "BOOTSEL"}, "mcu", (fl, "1"))
    B.add(PT.push(), {"1": "BOOTSEL", "2": "GND"}, "mcu", (fl, "1"))                    # USB boot
    xt = B.add(PT.crystal(), {"1": "XIN", "2": "GND", "3": "XOUT", "4": "GND"}, "mcu", (mcu, "20"))
    B.add(PT.res("1k"), {"1": "XOUT_R", "2": "XOUT"}, "mcu", (xt, "3"))
    B.add(PT.cap("15pF"), {"1": "XIN", "2": "GND"}, "mcu", (xt, "1"))
    B.add(PT.cap("15pF"), {"1": "XOUT", "2": "GND"}, "mcu", (xt, "3"))
    B.add(PT.res("330"), {"1": "LED", "2": "LED_A"}, "mcu", (mcu, "37"))
    B.add(PT.led(), {"1": "GND", "2": "LED_A"}, "mcu", (mcu, "37"))
    B.add(PT.pin_header(3, name="SWD"), {"1": "SWCLK", "2": "GND", "3": "SWDIO"}, "mcu")
    B.add(PT.res("10k"), {"1": "+3V3", "2": "CHIP_RST_N"}, "mcu", (mcu, "7"))
    # ---------------- the dies
    pkg = spec.get("package_pins") or PT.package_for(spec["pads"], spec["die_mm"])
    B.spec["package_pins"] = pkg
    link = lambda k, s: f"LINK{k}_{s}"
    for k in range(n):
        chip = PT.hardwire_chip(spec["pads"], pkg, spec.get("chip_name", "hardwire"))
        nets = {}
        for num, name in chip.pins:
            if name == "NC":
                continue
            net = {"VDD": "+1V2", "VSS": "GND", "IOVDD": "+3V3", "IOVSS": "GND", "clk": f"CLK{k}",
                   "rst_n": "CHIP_RST_N", "sck": "SCK", "cs_n": f"CS{k}_N", "mosi": "MOSI", "miso": "MISO",
                   "irq": f"IRQ{k}", "rx_strobe": link(k, "STROBE"), "rx_valid": link(k, "VALID"),
                   "tx_strobe": link(k + 1, "STROBE"), "tx_valid": link(k + 1, "VALID")}.get(name)
            if net is None and name.startswith("rx_d"):
                net = link(k, "D" + name[4:])
            if net is None and name.startswith("tx_d"):
                net = link(k + 1, "D" + name[4:])
            nets[num] = net
        u = B.add(chip, nets, f"die{k}")
        for num, name in chip.pins:
            if name in ("VDD", "IOVDD"):
                B.add(PT.cap("100nF"), {"1": "+1V2" if name == "VDD" else "+3V3", "2": "GND"}, f"die{k}", (u, num))
        first_vdd = next(num for num, nm in chip.pins if nm == "VDD")
        first_io = next(num for num, nm in chip.pins if nm == "IOVDD")
        B.add(PT.cap("10uF", "0603"), {"1": "+1V2", "2": "GND"}, f"die{k}", (u, first_vdd))
        B.add(PT.cap("4.7uF", "0603"), {"1": "+3V3", "2": "GND"}, f"die{k}", (u, first_io))
        clk_pin = next(num for num, nm in chip.pins if nm == "clk")
        osc = B.add(PT.oscillator(spec.get("clock_mhz", 50.0)),
                    {"1": "+3V3", "2": "GND", "3": f"CLK{k}_R", "4": "+3V3"}, f"die{k}", (u, clk_pin))
        B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, f"die{k}", (osc, "4"))
        B.add(PT.res("22"), {"1": f"CLK{k}_R", "2": f"CLK{k}"}, f"die{k}", (u, clk_pin))
    # ---------------- link headers: chain boards into longer pipelines
    def link_header(k, name):
        sig = ["STROBE", "VALID"] + [f"D{i}" for i in range(lanes)]
        nets, pin = {}, 1
        for s in sig:
            nets[str(pin)] = link(k, s)
            nets[str(pin + 1)] = "GND"
            pin += 2
        return B.add(PT.pin_header(2 * len(sig), 2, name), nets, "links")
    link_header(0, "LINK_IN")
    link_header(n, "LINK_OUT")
    for _ in range(4):
        B.add(PT.mounting_hole(), {}, "holes")
    B.assign_refs()
    return B


# ------------------------------------------------------------------ one board for a whole big system
STACK10 = [("F.Cu", "signal"), ("In1.Cu", "power"), ("In2.Cu", "signal"), ("In3.Cu", "power"),
           ("In4.Cu", "power"), ("In5.Cu", "power"), ("In6.Cu", "power"), ("In7.Cu", "signal"),
           ("In8.Cu", "power"), ("B.Cu", "signal")]
# In1/In3/In6 ground, In4 one core-supply island per die, In5 +12 V, In8 +3.3 V; signals on F, In2, In7, B
PLANES_BIG = {"GND": "In1.Cu", "+12V": "In5.Cu", "+3V3": "In8.Cu"}


def build_big(spec: dict) -> Board:
    """every die of a big system on one board: dies in flip-chip BGAs on a snake grid (link out of
    one die straight into link in of the next), a 12 V point-of-load module per die for its core
    supply, EPS 12 V inputs, an RP2040 host bridge whose chip selects go through 74HC595 shift
    registers (one per 8 dies), and the last die's done interrupt.
    spec: name, dies, lanes, chip_w (W per die), core_v, clock_mhz (reference clock per die)"""
    n = spec["dies"]
    lanes = spec.get("lanes", 64)
    B = Board(spec.get("name", "hardwire"), spec=dict(spec))
    B.stack, B.thickness = STACK10, 1.6
    B.planes = dict(PLANES_BIG)
    core_a = spec.get("chip_w", 10.0) / spec.get("core_v", 0.75)
    amps12 = n * spec.get("chip_w", 10.0) / 12.0 / 0.88 + 1.0
    # ---------------- 12 V entry and 3.3 V
    neps = max(1, -(-int(amps12) // 24))             # 4 x ~6 A per EPS connector, with margin
    for _ in range(neps):
        j = B.add(PT.eps12v(), {str(i): ("GND" if i <= 4 else "+12V") for i in range(1, 9)}, "power")
        for _ in range(2):
            B.add(PT.cap("22uF", "1206"), {"1": "+12V", "2": "GND"}, "power", (j, "5"))
    r3 = B.add(PT.r78("3.3"), {"1": "+12V", "2": "GND", "3": "+3V3"}, "power")
    B.add(PT.cap("10uF", "0805"), {"1": "+12V", "2": "GND"}, "power", (r3, "1"))
    B.add(PT.cap("22uF", "0805"), {"1": "+3V3", "2": "GND"}, "power", (r3, "3"))
    # ---------------- host bridge (USB data only; the board runs from 12 V)
    usb = B.add(PT.usb_c(), {"A1": "GND", "B1": "GND", "A5": "CC1", "B5": "CC2", "A6": "USB_DP_C", "B6": "USB_DP_C",
                             "A7": "USB_DM_C", "B7": "USB_DM_C", "S1": "GND"}, "mcu")
    B.add(PT.res("5.1k"), {"1": "CC1", "2": "GND"}, "mcu", (usb, "A5"))
    B.add(PT.res("5.1k"), {"1": "CC2", "2": "GND"}, "mcu", (usb, "B5"))
    g = {"GPIO2": "SCK", "GPIO3": "MOSI", "GPIO4": "MISO", "GPIO5": "CHIP_RST_N", "GPIO25": "LED",
         "GPIO6": "CS_SER", "GPIO7": "CS_SRCLK", "GPIO8": "CS_RCLK", "GPIO14": f"IRQ{n - 1}"}
    mcu_nets = {}
    for num, name in PT.RP2040_PINS.items():
        net = {"IOVDD": "+3V3", "USB_VDD": "+3V3", "ADC_AVDD": "+3V3", "VREG_IN": "+3V3", "DVDD": "+1V1",
               "VREG_VOUT": "+1V1", "GND": "GND", "TESTEN": "GND", "XIN": "XIN", "XOUT": "XOUT_R", "RUN": "RUN",
               "SWCLK": "SWCLK", "SWDIO": "SWDIO", "USB_DM": "USB_DM", "USB_DP": "USB_DP",
               "QSPI_SS": "QSPI_SS", "QSPI_SCLK": "QSPI_SCLK", "QSPI_SD0": "QSPI_SD0", "QSPI_SD1": "QSPI_SD1",
               "QSPI_SD2": "QSPI_SD2", "QSPI_SD3": "QSPI_SD3"}.get(name, g.get(name))
        if net:
            mcu_nets[str(num)] = net
    mcu = B.add(PT.rp2040(), mcu_nets, "mcu")
    for num, name in PT.RP2040_PINS.items():
        if name in ("IOVDD", "USB_VDD", "ADC_AVDD", "VREG_IN"):
            B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, "mcu", (mcu, str(num)))
        if name == "DVDD":
            B.add(PT.cap("100nF"), {"1": "+1V1", "2": "GND"}, "mcu", (mcu, str(num)))
    B.add(PT.cap("1uF"), {"1": "+1V1", "2": "GND"}, "mcu", (mcu, "45"))
    B.add(PT.res("27"), {"1": "USB_DP", "2": "USB_DP_C"}, "mcu", (mcu, "47"))
    B.add(PT.res("27"), {"1": "USB_DM", "2": "USB_DM_C"}, "mcu", (mcu, "46"))
    B.add(PT.res("10k"), {"1": "+3V3", "2": "RUN"}, "mcu", (mcu, "26"))
    B.add(PT.push(), {"1": "RUN", "2": "GND"}, "mcu", (mcu, "26"))
    fl = B.add(PT.flash(), {"1": "QSPI_SS", "2": "QSPI_SD1", "3": "QSPI_SD2", "4": "GND", "5": "QSPI_SD0",
                            "6": "QSPI_SCLK", "7": "QSPI_SD3", "8": "+3V3"}, "mcu")
    B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, "mcu", (fl, "8"))
    B.add(PT.res("10k"), {"1": "+3V3", "2": "QSPI_SS"}, "mcu", (fl, "1"))
    B.add(PT.res("1k"), {"1": "QSPI_SS", "2": "BOOTSEL"}, "mcu", (fl, "1"))
    B.add(PT.push(), {"1": "BOOTSEL", "2": "GND"}, "mcu", (fl, "1"))
    xt = B.add(PT.crystal(), {"1": "XIN", "2": "GND", "3": "XOUT", "4": "GND"}, "mcu", (mcu, "20"))
    B.add(PT.res("1k"), {"1": "XOUT_R", "2": "XOUT"}, "mcu", (xt, "3"))
    B.add(PT.cap("15pF"), {"1": "XIN", "2": "GND"}, "mcu", (xt, "1"))
    B.add(PT.cap("15pF"), {"1": "XOUT", "2": "GND"}, "mcu", (xt, "3"))
    B.add(PT.res("330"), {"1": "LED", "2": "LED_A"}, "mcu", (mcu, "37"))
    B.add(PT.led(), {"1": "GND", "2": "LED_A"}, "mcu", (mcu, "37"))
    B.add(PT.pin_header(3, name="SWD"), {"1": "SWCLK", "2": "GND", "3": "SWDIO"}, "mcu")
    B.add(PT.res("10k"), {"1": "+3V3", "2": "CHIP_RST_N"}, "mcu", (mcu, "7"))
    # chip selects: 74HC595 chain, die k on output k % 8 of register k // 8
    ser = "CS_SER"
    qn = ["QA", "QB", "QC", "QD", "QE", "QF", "QG", "QH"]
    for j in range(-(-n // 8)):
        sr = PT.hc595()
        num = {nm: p for p, nm in sr.pins}
        nets = {num["GND"]: "GND", num["VCC"]: "+3V3", num["SRCLR_N"]: "+3V3", num["OE_N"]: "GND",
                num["SRCLK"]: "CS_SRCLK", num["RCLK"]: "CS_RCLK", num["SER"]: ser}
        for b in range(8):
            if 8 * j + b < n:
                nets[num[qn[b]]] = f"CS{8 * j + b}_N"
        ser = f"CS_CHAIN{j}"
        nets[num["QH_S"]] = ser if 8 * (j + 1) < n else None
        nets = {k: v for k, v in nets.items() if v}
        u = B.add(sr, nets, "mcu")
        B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, "mcu", (u, num["VCC"]))
    # ---------------- the dies
    link = lambda k, s: f"LINK{k}_{s}"
    for k in range(n):
        chip = PT.big_chip(lanes, name=spec.get("chip_name", "hardwire"))
        nets = {}
        for num, name in chip.pins:
            net = {"VDD": f"VCORE{k}", "VSS": "GND", "IOVDD": "+3V3", "IOVSS": "GND", "clk": f"CLK{k}",
                   "rst_n": "CHIP_RST_N", "sck": "SCK", "cs_n": f"CS{k}_N", "mosi": "MOSI", "miso": "MISO",
                   "irq": f"IRQ{k}" if k == n - 1 else None}.get(name)
            if name.startswith("rx_"):
                net = "GND" if k == 0 else link(k, name[3:].upper())          # die 0: link in tied off
            if name.startswith("tx_"):
                net = link(k + 1, name[3:].upper()) if k < n - 1 else None    # last die: link out unused
            if net:
                nets[num] = net
        u = B.add(chip, nets, f"die{k}")
        vdd = [num for num, nm in chip.pins if nm == "VDD"]
        iov = [num for num, nm in chip.pins if nm == "IOVDD"]
        pol = PT.pol_module(20 if core_a <= 16 else 40)
        p = B.add(pol, {"2": "+12V", "3": "GND", "4": f"VCORE{k}", "5": "GND", "6": f"TRIM{k}", "7": f"VCORE{k}"},
                  f"die{k}")
        B.add(PT.res("Rtrim 0.75V"), {"1": f"TRIM{k}", "2": "GND"}, f"die{k}", (p, "6"))
        for _ in range(2):
            B.add(PT.cap("22uF", "1206"), {"1": "+12V", "2": "GND"}, f"die{k}", (p, "2"))
        for _ in range(4):
            B.add(PT.cap("100uF", "1206"), {"1": f"VCORE{k}", "2": "GND"}, f"die{k}", (p, "4"))
        for i in range(8):
            B.add(PT.cap("22uF", "0805"), {"1": f"VCORE{k}", "2": "GND"}, f"die{k}", (p, "4"))
        for i in range(4):
            B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, f"die{k}", (u, iov[i * len(iov) // 4]))
        clk_pin = next(num for num, nm in chip.pins if nm == "clk")
        osc = B.add(PT.oscillator(spec.get("clock_mhz", 100.0)),
                    {"1": "+3V3", "2": "GND", "3": f"CLK{k}_R", "4": "+3V3"}, f"die{k}", (u, clk_pin))
        B.add(PT.cap("100nF"), {"1": "+3V3", "2": "GND"}, f"die{k}", (osc, "4"))
        B.add(PT.res("22"), {"1": f"CLK{k}_R", "2": f"CLK{k}"}, f"die{k}", (u, clk_pin))
        B.planes[f"VCORE{k}"] = "In4.Cu"
    for _ in range(4):
        B.add(PT.mounting_hole(), {}, "holes")
    B.big = True
    B.spec["package"] = chip.footprint.name
    B.assign_refs()
    return B
