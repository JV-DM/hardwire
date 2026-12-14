# Mask ROM: how the weights become layout

`hardwire.rom` generates the chip's weight memories as hard macros in IHP SG13G2 130 nm.

## The cell

One NMOS transistor per bit. A 1-bit is a via that connects the transistor's drain to the
column's bitline; a 0-bit has no via. Only the via layer depends on the weights, so every
model is the same array with a different via pattern. The idea comes from Ankhdjet
(arXiv 2608.26206, SKY130); hardwire's layout for SG13G2 is its own, with a shared-source
cell of 0.39 µm².

To read a word, every bitline is first charged high. Then one wordline turns on, and each
column whose selected cell has a via is pulled low. Standard-cell logic samples the result.
One read per clock cycle; data arrives the cycle after the address.

## The numbers

| | value |
|---|---|
| Cell | 0.51 × 0.765 µm = 0.39 µm² per bit |
| Macro (with tap and precharge rows) | 0.42 µm²/bit at 256 rows × 128 columns (array only) |
| Macro with its routing pins and power straps (what the chip flow places) | 0.47 µm²/bit at 256 × 64 |
| With decode, column mux, output register and wordline drivers | 0.56 µm²/bit (4096 × 64 bank) |
| Read at the slow corner, 256-row bitline | discharge 1.7 ns, precharge 4.5 ns |

The full record, with every macro checked and every corner, is in
[results/mask_rom.md](../results/mask_rom.md).

## Checking a macro yourself

```python
from hardwire.rom.layout import RomLayout
from hardwire.rom import views
bits = [[(r * 7 + c) % 3 == 0 for c in range(64)] for r in range(256)]   # rows x columns of 0/1
L = RomLayout(bits, "my_rom").build()
L.write("my_rom.gds"); open("my_rom.cir", "w").write(views.lvs_netlist(L))
```

```bash
tools/rom_signoff.sh drc my_rom.gds my_rom drc.lyrdb
tools/rom_signoff.sh lvs my_rom.gds my_rom my_rom.cir lvs.lvsdb
```

In a chip package the macros are in `rom/`, for example:

```bash
tools/rom_signoff.sh drc rom/llm_wrom_b0_seg0.gds llm_wrom_b0_seg0 drc.lyrdb
tools/rom_signoff.sh lvs rom/llm_wrom_b0_seg0.gds llm_wrom_b0_seg0 rom/llm_wrom_b0_seg0.cir lvs.lvsdb
```

`hardwire chip` runs these automatically when `IHP_PDK` and KLayout 0.30.5+ are available
(see [getting-started.md](getting-started.md)).

## Pins for place-and-route

The array is wired for the full-chip flow (`hardwire layout`, [layout.md](layout.md)):

- **Wordlines and `PRE_N`.** They leave the array on Metal3 stubs. Each stub jogs onto the
  chip's 0.42 µm Metal3 track grid. The two rows of a cell pair are 0.51 µm apart, so the lower
  one jogs down and the upper one up; neighbours stay at least 0.22 µm apart.
- **Track alignment.** The flow places macros on that grid, so every wordline pin sits on a
  routing track and the router connects straight to it.
- **Bitline pins** are 2 µm tall on Metal2 at the top edge.
- **Power.** VDD and VSS come in on two Metal4 straps on the left edge, with via stacks down to
  the Metal1 buses. The chip power grid lands on them with Metal5.
- **LEF obstructions** cover everything except the pin ends, so the router never runs into the
  stubs, jogs or landing pads.

DRC (IHP deck) is clean and LVS matches with the pins in place.

## ECC

`bank.build(..., ecc=True)` (and `rom.emit(..., ecc=True)` for the engine's ROMs) stores a SECDED
Hamming code with every word: 8 check bits per 64 data bits, so the arrays grow by 12.5%.
- The wrapper corrects one wrong bit per code word on its way to the output register.
- It flags each read with `ce` (corrected) or `ue` (two wrong bits in one code word). On the die
  these feed the `ECC` register.
- A defect that hits one cell or one bitline costs one bit per code word, so it is corrected. A
  broken wordline or decoder still kills the bank: spare rows would be the next step.
- `tests/test_rom.py` inverts single bits in a third of the words and two bits in three words:
  the singles read back corrected and the doubles are flagged.

## Limits

The decoders and wordline drivers are synthesized standard cells placed next to each macro by
the chip flow, not drivers matched to the row pitch. That costs some area and decode delay,
but nothing has to be routed into the array.
