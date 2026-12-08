# Layout and board results

Every number here was produced by `hardwire layout` and `hardwire board` in this repository, on
open tools only:

- Yosys and OpenROAD (2.0-12381);
- KLayout 0.30 with IHP's own DRC and LVS decks;
- KiCad 7.0.11 and Freerouting 1.9.

## The die, end to end (flow test die)

A small die that exercises every part of the flow:

- the full pad ring;
- the SPI host port;
- one IHP SRAM macro (64 × 64), clocked on the falling edge;
- one generated mask-ROM macro (512 × 16 words) with its decoder and sampler;
- the link pins.

<p align="center"><img src="../docs/img/die-test-chip.png" width="560" alt="Flow test die: seal ring, 32 I/O cells with bond pads, SRAM and ROM macros, routed core"></p>

| check | result |
|---|---|
| die | 1.555 × 1.558 mm (2.42 mm²), 32 I/O cells, 70 µm bond pads, IHP seal ring |
| detailed routing (OpenROAD) | 0 violations |
| hold at 25 MHz, typical corner | met (+0.12 ns) after hold repair |
| **DRC**, IHP deck, main rule tables, full GDS | **0 errors**. IHP's recommended pad-exit lengths (`Pad.fR_*`) are not met by the IHP pad cells themselves. They are listed, not counted. |
| **LVS**, IHP deck, everything inside the I/O ring | **netlists match**: standard cells, the ROM array transistor by transistor, every wire. The SRAM is compared at its pins. |
| run time on 2 cores | about 20 minutes, mostly DRC (11 min) and LVS (4 min) |

## The board

| | 1 die | 2 dies |
|---|---|---|
| size | 74 × 50 mm, 4 layers | 98 × 50 mm, 4 layers |
| parts / nets | 65 / 48 | 79 / 58 |
| die package | QFN-40 6 × 6 mm | QFN-40 6 × 6 mm |
| plane fan-out vias | 98 | 131 |
| routed tracks / vias (after the pours) | 546 / 132 | 704 / 187 |
| **KiCad DRC** | **0 violations, 0 unconnected pads** | **0 violations, 0 unconnected pads** |
| **schematic vs board** (KiCad's own netlist export) | **0 differences over 233 pins** | **0 differences over 299 pins** |
| autorouting time | 11 min | 21 min |
| fab files | Gerbers + drill (zip), pick-and-place, BOM with 28 lines, schematic PDF | same |

<p align="center"><img src="../docs/img/board-2die-top.png" width="720" alt="Two-die board, top layer"></p>

## Through the pads, in simulation

`tests/test_chiptop.py` drives `chip_top` through its pad cells with the SPI transactions of the
board firmware:

- **1 die.** The integer model's tokens and logits come back bit-exact. The die uses mask-ROM
  weights and tables and the SRAM macros on the falling edge. The `CYCLES` register equals the
  cycle model on every token.
- **3 dies on the serial link.** Bit-exact. Every die's cycle count equals the instruction-level
  cycle model.

`tests/test_board.py` runs the real firmware and host program against stand-in dies speaking the
same register protocol. The text matches the integer model.

## The full engine on one die

A 2-layer, 32-dim model with the generated engine (one bank, one head):

| step | result |
|---|---|
| synthesis | 358,672 cells, 4.96 mm² of standard cells, 36,956 flip-flops |
| ROM | 16 array macros (weights, classifier, requantization, SiLU, RoPE): 0.17 mm² |
| floorplan | 3.825 × 3.826 mm die, 16 macros on shelves |
| placement / clock tree | done: 7.5 min / 5.5 min, no hold violations after the tree |
| routing | not finished: after more than an hour, global routing was still working through congestion on a 2-core, 8 GB machine. A first attempt ran out of memory, so global and detailed routing now run in separate processes. |

The engine dominates the die: the weights of a model this small take 3% of it. Its wide
arithmetic is what congests the router. Engine area and timing are therefore the next step,
not the flow itself.

## One board for Kimi K2: 32 dies

`hardwire board --plan kimi-k2 --node n3 --wbits 2 -o kimi_board`

![32-die Kimi K2 board, top copper](../docs/img/board-kimi-k2-32die-top.jpg)

| item | result |
|---|---|
| board | 494 × 286 mm, 10 layers (signals on F.Cu, In2, In7, B.Cu) |
| parts / nets | 792 parts, 2,220 nets; 32 dies in 35 × 35 mm, 673-ball BGAs |
| chip-to-chip links | 2,046 nets laid down directly: 1,848 straight between neighbours, 198 round the row ends |
| plane fan-out | 19,186 vias, no pad left out |
| other nets | 139 nets (host bus, chip selects, trim, clocks) grid-routed in 13 s, none failed |
| KiCad DRC | 0 violations, 0 unconnected pads |
| schematic vs board | 0 mismatches over 23,226 pins |
| copper | 25,158 track segments, 21,668 vias |
| whole flow | 32 min on 2 cores, most of it KiCad's zone fill, DRC and renders |
| speed estimate | about 2,290 tokens/s (64-lane link at 1.5 GHz, 2.42 µs per hop) |

Freerouting was tried first. On this board it ran for hours without finishing a pass, and on an
8-die cut it left most nets unrouted. Hence the direct link routing and the grid router.
The die package, the regulator land pattern and the per-die PLL still need to come from the
packaging house and the parts actually bought (see `docs/board.md`).
