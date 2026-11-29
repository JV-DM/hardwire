# From package to silicon

A `hardwire chip` package is verified up to its hardened ROM macros. A foundry needs one
complete, rule-clean chip layout. This page explains the open items on
`TAPEOUT_CHECKLIST.md` and the ways to get chips made.

## Remaining steps

| step | why it is needed | status in hardwire |
|---|---|---|
| KV cache and score buffer as SRAM macros | the RTL models them as behavioural memories; on silicon they must be IHP SRAM macros (`RM_IHPSG13_*`), which are synchronous like the ROMs | open |
| Pitch-matched wordline drivers | the ROM rows are 0.765 µm apart, too dense to route hundreds of wordlines from standard cells | open |
| Floorplan, place and route | position the ROM and SRAM macros, place the engine's standard cells, route everything (OpenROAD, as the small-network flow already does) | open for the LLM chip |
| Static timing at the slow corner | prove the clock target on the routed chip; the ROM Liberty views in `rom/*_ss.lib` provide the macro timing | open |
| Pad ring and bond-out | I/O cells (IHP `sg13g2_io`), power pads, a pinout for the package | open |
| Full-chip DRC (with metal fill) and LVS | the foundry's acceptance check on the final GDS | open (done per ROM macro) |

## Ways to get chips made

These prices were published in 2025–2026; check the current ones before you plan.

| route | what you get | approximate cost |
|---|---|---|
| [Tiny Tapeout](https://tinytapeout.com) (IHP shuttle) | a 160 × 100 µm tile on a shared chip; enough for the small-network flow, not an LLM | about €50–200 |
| IHP open-source MPW | your own die on IHP's shared run for open-PDK designs; around €2,800/mm² was announced for SG13G2 | stories260K at about 5–7 mm²: €14–20k |
| Europractice (IHP, TSMC, GlobalFoundries) | shared runs at many nodes, through universities and companies | IHP about €7,300/mm²; TSMC 28 nm from about €10,600 for 1 mm² |
| Dedicated mask set | your own wafers | about $1M at 28 nm, more than $10M at 7 nm |

## Recommended path

1. Verify a small network on Tiny Tapeout: this proves the flow produces working silicon.
2. Build stories260K as a complete chip on an IHP shuttle: this is the first real LLM chip.
3. Use `hardwire plan` and a demo slice of a large model (one matrix or one layer on one
   die, the rest on a host computer) to show the approach scales.
