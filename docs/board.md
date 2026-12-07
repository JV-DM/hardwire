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
