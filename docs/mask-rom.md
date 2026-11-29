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
| Macro (with tap and precharge rows) | 0.42 µm²/bit at 256 rows × 128 columns |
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

## Limits

The wordline drivers are synthesized standard cells today. A production version needs
drivers matched to the 0.765 µm row pitch, so that hundreds of wordlines don't have to be
routed into the macro. That item is on every package's tape-out checklist.
