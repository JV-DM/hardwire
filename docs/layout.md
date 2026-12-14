# Full-chip layout (`hardwire layout`)

`hardwire chip` stops at verified RTL plus hardened ROM macros. `hardwire layout` goes the rest of
the way to one die a fab can take: a GDSII with the pad ring, every memory as a macro, the engine
placed and routed, metal fill, the IHP seal ring, and the IHP sign-off decks run on the result.

```bash
hardwire layout model.bin tok.bin -o layout_out \
    --platform ~/OpenROAD-flow-scripts/flow/platforms/ihp-sg13g2 --clock-ns 40 [--lvs]
```

Every step writes its own files, so a long run can be resumed with `--from STEP`.

| step | what happens |
|---|---|
| `roms` | Weight, classifier, requantization, SiLU and RoPE tables become mask-ROM array macros (GDS, LEF, typical and slow Liberty, LVS netlist) plus their decode/sense RTL |
| `synth` | Yosys maps `chip_top` (engine, SPI port, link, pad cells) to SG13G2 standard cells; SRAMs, ROM arrays and I/O cells stay macros |
| `floorplan` | Die size from cell and macro area; pad ring (IHP `sg13g2_io`, 70 µm bond pads); macros on shelves with channels for their periphery; power grid |
| `place`, `cts` | Global and detailed placement, electrical repair, clock tree, setup and hold repair |
| `route` | Global and detailed routing on Metal2–Metal5, antenna repair, filler cells, metal fill, timing and power reports |
| `gds` | DEF plus the GDS of every cell merged into one stream, seal ring added, picture rendered |
| `signoff` | IHP KLayout DRC (main rule tables) on the whole chip; with `--lvs`, IHP LVS of everything inside the I/O ring against the netlist OpenROAD writes |

## What the die contains

`hardwire.llm.chiptop` wraps the engine in what a real die needs:

- **Host port.** An SPI target (mode 0) with a small register map: token in, position, start,
  status, token out, best logit, cycle count, clock control (`CLK`, 0x0B) and ROM error count
  (`ECC`, 0x0C). The `IRQ` pin goes high when a token is done.
- **Clock.** The die boots on its reference clock pin. A die built with `pll=True` has a clock
  generator in front of the core:
  - the host sets the PLL multiplier, enables the PLL and waits for lock;
  - it then moves the core over through a glitch-free switch, which only goes over to a locked
    PLL; every register keeps its value;
  - the PLL itself is the foundry's macro (`llm_pll`). Simulation uses a behavioural model.
  The IHP test die has no PLL: its core runs straight from the pin, and `CLK` reads "not
  present".
- **Chip-to-chip link.** Four data wires, a valid wire and a strobe. Die *k* sends the residual,
  the activation and the best logit so far to die *k+1*, which then starts on its own. Beats are
  four core clocks long and the receiver samples through two-flop synchronizers. Dies therefore
  only need the same clock frequency, not the same phase.
- **Memories that exist as silicon.**
  - The KV cache and the attention score buffer use IHP SRAM macros clocked on the falling edge.
    The engine reads them as if they were asynchronous.
  - The SiLU and RoPE tables use mask ROMs whose output latch is transparent in the second half
    of the cycle, so they also read like asynchronous tables.
  - Memories under 16 kbit stay flip-flops.
- **Pad ring.** About 35 IHP I/O cells:
  - signal pins: clock, reset, 4 SPI, IRQ, 6 link in, 6 link out;
  - one core and one I/O supply pair per side.

`tests/test_chiptop.py` drives `chip_top` through its pads with the same SPI transactions the
board firmware uses. Tokens and logits must equal the integer model, and the `CYCLES` register
must equal the cycle model, in five cases:
- one die with mask-ROM weights;
- the same die with ECC on its weight ROMs and 40 inverted ROM bits (it stays bit-exact, and the
  `ECC` register counts the corrected reads);
- a 3-die chain on the serial link;
- the same chain on the fast link, each die on its own clock phase;
- the fast chain again with every die on its own PLL (×4), switched over by the host before
  the first token.

## ROM macros made routable

The array macros now come with what place-and-route needs:

- **Wordlines and `PRE_N`.** They leave the array on Metal3 stubs. Each stub jogs onto the chip's
  0.42 µm Metal3 track grid: the lower row of a cell pair jogs down, the upper row up, so
  neighbours stay ≥ 0.22 µm apart.
- **Track alignment.** Macros are placed on that grid, so every wordline pin sits on a routing track.
- **Bitline pins** are 2 µm tall on Metal2.
- **Power** comes in on two Metal4 straps for the chip grid to land on.
- **Signoff.** DRC is clean on the IHP deck and LVS matches, as before.

## Signoff details

- **DRC** runs the IHP deck (main tables) on the full GDS with the seal ring.
  - IHP's recommended rules, the ones with an `R` in their name such as `Pad.fR` exit
    lengths, are listed separately, not as errors. They come from the IHP pad cells themselves.
  - Where the detailed router leaves a corner notch thinner than the deck allows, the GDS
    writer closes it. It only adds metal that stays 0.21 µm from every other shape.
- **LVS** compares the standard cells, the ROM arrays (transistor level, every via) and every
  wire with the CDL netlist OpenROAD writes.
  - The SRAM macros are compared at their pins: IHP verifies their insides.
  - The I/O ring (pad cells, bond pads, corner and filler cells) is IHP's verified library and
    is left out on both sides. The routed connections to it are checked by the router and by DRC.

## Results

[results/layout_and_board.md](../results/layout_and_board.md) has the numbers:

- **Flow test die** (pad ring, SPI port, SRAM and ROM macros): 1.56 mm, routed with 0
  violations, 0 DRC errors on IHP's deck, LVS match.
- **Full engine:** 359k cells, a 3.8 mm die.
