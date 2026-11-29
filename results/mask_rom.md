# Mask-ROM generator for IHP SG13G2 (`hardwire.rom`)

The weight memories of the LLM engine are now generated as via-programmed mask-ROM hard
macros instead of being assumed. The architecture follows the idea Ankhdjet
(arXiv 2608.26206, SKY130) uses: one transistor per weight, the weights encoded only in one
via layer, full-swing digital sampling of clocked-precharge bitlines, and all decode/sense
logic in synthesized standard cells. The layout is an independent implementation for
SG13G2 with a denser cell.

## Cell and array

- **1T NOR ROM cell, shared source.** Each column is N+ diffusion cut into pairs of cells
  that share a grounded source contact; each cell has its own drain contact and Metal1 pad.
  A 1-bit is a Via1 from the drain pad to the column's Metal2 bitline; a 0-bit has no via
  (floating drain). Only the Via1 mask depends on the weights.
- Cell: W/L = 0.30/0.13 µm, pitch 0.51 × 0.765 µm = **0.39 µm²/bit**.
  For comparison, Ankhdjet's SKY130 cell is 2.21 µm² per ternary weight.
- Substrate-tap row every 32 cell rows (LU.b, ≤ 20 µm to a tie).
- Precharge row: one PMOS per bitline (gate PRE_N) in an N-well, with an N+ well-tie strip
  under it (LU.a).
- Macro density including the tap and precharge rows: 0.52 µm²/bit at 64 × 16,
  0.43 at 256 × 64, 0.42 at 256 × 128.

## Signoff (IHP's own KLayout decks)

| check | result |
|---|---|
| DRC, IHP `ihp-sg13g2.drc` main tables (all FEOL/BEOL rules; density is a chip-level fill step) | **0 violations** on 64×16, 128×32 (empty), 256×64 (50% and 100% programmed), and a real stories260K weight segment (256 × 256, 23,559 vias) |
| LVS, IHP `sg13g2.lvs` against the generated transistor netlist | **match** on 32×8 (256 NMOS + 8 PMOS extracted) and 256×64 (16,384 cells); a schematic with one bit flipped is rejected |

KLayout ≥ 0.30.5 is needed. `tools/rom_signoff.sh` runs both decks from a Qt-free KLayout
build through `strmrun` (`tools/kl_drc_batch.rb` loads the DRC/LVS DSL).

## Read timing (transistor level, IHP PSP models)

These figures come from VACASK (OSDI PSP103 compiled from the PDK's Verilog-A) on
testbenches generated from the layout geometry. The worst case is assumed: every cell on
the bitline programmed, the selected cell at the far end, and estimated wire RC.

| bitline rows | discharge to 0.3·VDD (ss, 1.08 V, 125 °C) | precharge to 0.9·VDD (ss) | droop over 20 ns (ff, 125 °C) |
|---|---|---|---|
| 64 | 0.55 ns | 1.35 ns | 72 mV |
| 128 | 0.94 ns | 2.37 ns | 80 mV |
| 256 | 1.71 ns | 4.48 ns | 85 mV |
| 512 | 3.28 ns | 8.66 ns | 88 mV |

The wordline across 128 columns takes 0.45 ns (ss); across 256 columns, 1.46 ns. With
256-row segments a read fits in half a 50 MHz cycle with margin; a 100 MHz clock looks
reachable from the ROM side. The full table is in `rom_read_characterization.json`.

## Bank = segments + periphery

`bank.build` turns a ROM image into hard macros plus synthesizable periphery:

- it picks a column-mux factor, so one physical row holds several words and the array
  is near-square;
- it cuts the array into 256-row segments;
- the wrapper RTL holds the row decode, segment select, column mux and output register.

Timing: precharge while clk is high, evaluate while clk is low, capture on the rising edge.
The address is presented in cycle n and the data arrives in cycle n+1.

Total measured density (macros plus synthesized periphery, Yosys/ABC area mapping, plus one
buf_4 wordline driver per row):

| bank | µm²/bit |
|---|---|
| 1024 × 32 | 0.67 + 0.05 |
| 4096 × 64 | 0.50 + 0.06 = **0.56** (now the planner's ROM density, previously an assumed 1.5) |
| 2048 × 128 | 0.52 + 0.06 |

## In the LLM compiler

- The engine's weight, classifier and requantization ROMs are now **synchronous**. The core
  presents next cycle's address, using address lookahead, so there are **no wait states**:
  every configuration in `tests/test_llm_chip.py` is still bit-exact, and the cycle model
  is still exact.
- `hardwire.rom.emit` splits each ROM word into one physical ROM per engine bank and
  generates the bank macros.
- `run_chip --mask-rom` simulates the whole LLM with those banks: switch-level array models
  plus the real periphery RTL. stories260K with 8 banks and 8 heads gives 24 tokens
  bit-exact, with the same text as the float model.
- Every ROM of stories260K (int4, 8 banks) hardens to 32 GDS segments, **0.58 mm²** of
  macros in total.

## Effect on the projections (planner, 130 nm, 50 MHz)

| model, configuration | ROM before | ROM now | total before | total now |
|---|---|---|---|---|
| stories15M int4, 512 banks / 6 heads | 146 mm² | 55 mm² | 539 mm² | 447 mm² |
| stories110M int4, 1024 / 12 | 805 mm² | 300 mm² | 2,233 mm² | 1,729 mm² |
| Llama-1B shape int4, 4096 / 32 | 8,990 mm² | 3,356 mm² | 12,474 mm² | 6,840 mm² |

Two changes are behind these numbers:

- **ROM area:** the measured 0.56 µm²/bit replaces the assumed 1.5, so the ROM is 2.7×
  smaller.
- **Bank area:** it now depends on lane width. Measured bank units are 138k µm² for int8,
  108k for int4 and 92k for ternary; 70k of each is the requantization multiplier.

## Next

- Pitch-matched wordline drivers. The drivers are synthesized now, so routing hundreds of
  wordlines at 0.765 µm pitch is the open physical-integration task.
- Chip-level place and route with the macro LEF in OpenROAD.
- Share the requantization multiplier across banks; it is half of each bank unit.
- KV cache and score buffer in IHP SRAM macros (synchronous like the ROMs).
