# From package to silicon

A `hardwire chip` package is verified up to its hardened ROM macros. A foundry needs one
complete, rule-clean chip layout. This page explains the open items on
`TAPEOUT_CHECKLIST.md` and the ways to get chips made.

## Remaining steps

| step | why it is needed | status in hardwire |
|---|---|---|
| KV cache and score buffer as SRAM macros | the engine's memories must be IHP SRAM macros (`RM_IHPSG13_*`) on silicon | done: falling-edge SRAM wrappers, verified through the pads in simulation |
| ROM pins the router can reach | the ROM rows are 0.765 µm apart, too dense for plain routing | done: track-aligned Metal3 pins, Metal4 power straps; decoders are standard cells beside each array |
| Floorplan, place and route | position the macros, place and route the engine | done: `hardwire layout` ([layout.md](layout.md)) |
| Pad ring and bond-out | I/O cells, power pads, bond pads, a pinout for the package | done: 32 IHP I/O cells; the board compiler maps them to a QFN |
| Full-chip DRC (with metal fill) and LVS | the foundry's acceptance check on the final GDS | done on the flow test die (0 DRC errors, LVS match inside the I/O ring) |
| Static timing at the slow corner | prove the clock target on the routed chip | open: the full engine misses setup at 25 MHz; needs pipelining |
| Clock generation | big dies run at 1–1.5 GHz from a 100 MHz board clock | done in RTL: PLL hook, glitch-free switch, host bring-up, simulated on 3 dies; the PLL itself is foundry IP |
| ROM yield | large ROMs need to survive defects | done: optional SECDED ECC on the weight ROMs, verified with injected defects; spare rows still open |
| Package and board | get the die onto something a computer can talk to | done in software: `hardwire board` ([board.md](board.md)), up to a 32-chip Kimi K2 board; not yet built |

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
