# The board compiler (`hardwire board`)

`hardwire board` turns one die design, or a chain of them, into a printed circuit board a PCB
house can make and assemble. The output is a KiCad project with:

- schematic;
- routed 4-layer board;
- design-rule report;
- Gerbers and drill files;
- pick-and-place file and bill of materials;
- pictures of the board.

```bash
hardwire board layout_out -o board_out --dies 2      # pad ring and die size from `hardwire layout`
hardwire board -o board_out --dies 4                  # default pad ring, 2 mm dies
```

It needs KiCad 7 (`kicad-cli` and its `pcbnew` Python module) and Freerouting
(`FREEROUTING_JAR`). Freerouting 1.9 runs under `xvfb-run` when that is installed; 2.x runs
headless.

## What is on the board

```
USB-C ─ 5 V ─┬─ 3.3 V LDO ── RP2040, flash, oscillators, die I/O
             └─ 1.2 V buck(s) ── die cores (one 2 A converter per 1.5 A of load)

RP2040 (USB device) ── SPI + chip select + done IRQ per die ──┐
                                                             │
  LINK_IN ─▶ die 0 ─link─▶ die 1 ─link─▶ … die N-1 ─▶ LINK_OUT
             (each die: QFN package, own 3.3 V oscillator, decoupling at every supply pin)
```

- **The dies.** Each die sits in a QFN package chosen from the pad ring and die size (32 to 64
  pins). Package pins follow the pad ring counter-clockwise, so bond wires never cross. The
  exposed pad is ground.
- **Host bridge.** An RP2040 shows up as a USB serial port. It drives every die's SPI port,
  resets the dies and waits for the last die's done interrupt. Its 16 Mbit flash holds the
  firmware.
- **The chain.** Links go die to die across the board. The link headers continue the chain onto
  another board, so pipelines longer than eight dies are boards in a row.
- **Extras.** SWD header, reset and boot buttons, status LED, four M3 holes.

## One board for a whole system (`--plan`)

```bash
hardwire board --plan kimi-k2 --node n3 --wbits 2 -o kimi_board
```

This puts every die of a multi-chip plan on a single board. For Kimi K2 (n3, ternary) that is
32 dies on one 494 × 286 mm, 10-layer board.

- **Dies.** Each die sits in a 35 × 35 mm flip-chip BGA. The ball map puts link in on the west
  edge, link out on the east edge (same rows), the host port on the north edge, then a ground
  ring, with the core supply and ground in a checkerboard in the centre.
- **Snake grid.** The dies sit 8 to a row. Odd rows are turned 180°, so every link runs
  straight across a 14 mm channel to the next die, or around the row end at a turn.
  - `tests/test_board.py` checks that every lane of link out lands on the same row as the
    matching lane of the next die's link in.
  - The links are routed directly, not by the autorouter. Outer-column balls run on F.Cu
    straight out of the package; inner-column balls drop through a via between the two columns
    and run on In2 at the same height. At a row end the lanes go round in nested U-turns, so
    nothing crosses. For Kimi K2 that is 2,046 nets (1,848 straight, 198 round the turns), all
    finished before the autorouter starts.
- **Power per die.** Each die has its own 12 V → 0.75 V point-of-load module (20 A class) on its
  far side, with a trim resistor, bulk capacitors and its own core-supply island in the plane
  stack.
- **Power in.** 12 V comes in on EPS 8-pin connectors, one per 24 A of load. A SIP module makes
  3.3 V.
- **Host side.** A Raspberry Pi Pico module (the same RP2040, with its own flash, crystal and
  USB socket) is soldered down by its castellated edge. Its 2.54 mm pads route out easily, where
  a bare 0.4 mm-pitch RP2040 jams the router on a board this size. It picks dies through a chain
  of 74HC595 shift registers, one per row of 8 dies at the west end of that row, and reads only
  the last die's done interrupt.
  - `hardwire board` writes `firmware/board_config.py` next to `main.py`, so the same firmware
    drives both kinds of board.
- **Stack-up.** 10 layers:
  - signals on F.Cu, In2, In7 and B.Cu;
  - ground on In1, In3 and In6;
  - the per-die core islands on In4;
  - +12 V on In5 and +3.3 V on In8.

**The link.** The dies use the fast link (`chiptop` with `fast=True`): 64 lanes, one beat per
clock, a forwarded clock and an asynchronous FIFO.
- **Speed.** At 1.5 GHz a 28.7 KB Kimi hop takes about 2.4 µs. The plan's estimate becomes
  about 2,290 tokens/s on this board, against 2,318 with the plan's idealised 112 Gb/s links.
- **Simulated.** `tests/test_chiptop.py` runs 3 dies on this link, each on its own clock phase,
  bit-exact.

**Routing.** Freerouting does not scale to this board (tens of thousands of fan-out vias: hours
per pass, most nets left unrouted), so big boards use their own router:
- the 2,046 link nets are laid down directly (above);
- the rest (host bus, chip selects, trim, clocks: 139 nets for Kimi K2) go through
  `hardwire/board/gridroute.py`, a maze router on a 0.2 mm grid over the four signal layers;
  - every piece of copper already on the board is rasterised into per-layer "keep out" maps;
    each cell remembers which net may use it, so a net can touch its own copper;
  - the pins of bigger parts get a short corridor reserved straight out, so no other net runs
    across the front of a pin row;
  - a net that cannot reach a pin takes up the nets routed around its pins, goes first, and
    they are routed again after it.
- For Kimi K2 it routes all 139 nets in about 15 s, and KiCad's DRC then finds no violations
  and no unconnected pads.

**Before ordering.** The die package and the point-of-load module footprint are generic
outlines. The real substrate ball map comes from your packaging house, and the module footprint
from the module you buy. Each die also needs a PLL to make its core clock from the 100 MHz
oscillator.

## How it is laid out and routed

1. **Placement.**
   - Big parts sit at fixed spots: power entry bottom-left, host bridge top-left, dies in a row,
     link out on the right.
   - Every small part is placed by a spiral search out from the pin it serves, so decoupling
     capacitors sit next to their supply pins.
2. **Planes.**
   - The stack-up is signal / GND / +3V3 / signal.
   - A via fan-out connects each ground and 3.3 V pad straight into its plane.
   - Ground pins of a QFN tie into the exposed pad, which keeps the outside of the pin row free.
3. **Autorouting.**
   - Freerouting routes the rest, including the 1.2 V core supply as 0.25 mm tracks. The planes
     are taken out of its job, and the fan-out stays in its way as keepouts.
   - If KiCad still finds unconnected pads, the board is routed again from where it stopped.
4. **Checks.**
   - Ground pours on both outer layers, then every zone is filled.
   - KiCad DRC runs with prototype 4-layer rules: 0.127 mm clearance, 0.15 mm tracks, 0.45/0.2 mm
     fan-out vias.
   - The schematic netlist, exported by KiCad itself, is compared pin by pin with the board.

## Running it

Copy `hardwire/board/firmware/main.py` to the RP2040 as `main.py` (MicroPython). Then:

```bash
hardwire run-board tok512.bin --port /dev/ttyACM0 --prompt "Once upon a time" --steps 200
```

The protocol is one text line per token (`T token pos` → `R token logit cycles…`). The same
firmware runs in CPython against a stand-in for the dies (`--sim MODEL`): that is how
`tests/test_board.py` checks the firmware, host program and register protocol end to end. The
dies' side of the protocol is checked on the RTL by `tests/test_chiptop.py`.

## Before ordering

- **Footprints** are generated from package dimensions. Check them against the datasheets of
  the parts you actually buy, especially the USB-C receptacle, the inductor and the QFN of your
  packaging house.
- **The die package.** The die has to be packaged (QFN by a packaging service) or
  wire-bonded chip-on-board. Its pad ring order is in `layout_out/reports/layout.json`.
- **Core supply current** comes from OpenROAD's power report with a 2× margin. Measure it on the
  first silicon.
