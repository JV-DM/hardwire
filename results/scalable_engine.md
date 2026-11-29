# Scalable LLM engine: banked weight ROM + parallel attention

The engine has three parallelism knobs, chosen per model by the planner
(`python -m hardwire.llm.planner <model.bin or preset> --clock-mhz 50`):

| knob | what it does | silicon cost |
|---|---|---|
| banks (NB) | the weight ROM is split into NB banks, each with its own 8-lane multiply-accumulate unit; NB matrix rows are computed per cycle | 0.14 mm² per bank (synthesized, SG13G2) |
| heads (AP) | attention heads processed at the same time | 0.29 mm² per head unit (synthesized) |
| words per cycle (WPC) | 8-value words of each head handled per cycle (for head sizes above 8) | scales the head unit |

Embedding, RMSNorm, SiLU, RoPE and attention outputs work on 8 values per cycle.
All configurations use the same integer arithmetic, so every one of them is
checked bit-exactly against the same golden model.

## Verified in RTL simulation (bit-exact, every token and logit)

| model | banks | heads | words/cycle | cycles per token (first 20 tokens) |
|---|---|---|---|---|
| stories260K | 1 | 1 | 1 | 35,273 |
| stories260K | 8 | 8 | 1 | 4,954 |
| stories260K | 64 | 8 | 1 | 1,416 |
| random Llama, head size 16 | 1 | 1 | 1 | 12,598 |
| random Llama, head size 16 | 4 | 2 | 2 | 3,386 |

The original single-lane engine needed ~38,600 cycles per token on stories260K;
64 banks + 8 heads is 27x faster. The planner's cycle model matches the
simulation **exactly, on every token**, in all configurations.

## Area model

Measured: minimum core (1 bank, 1 head) 3.77 mm² cells; bank unit 0.14 mm²;
head unit 0.29 mm² (Yosys + ABC, IHP SG13G2, before place and route).
Assumed: mask ROM 1.5 um²/bit (no open ROM compiler for SG13G2); KV cache in
IHP SRAM macros at 3.75 um²/bit (from the macro LEF).

## Projections (planner)

"Modern node" is a rough order-of-magnitude assumption, not a measurement:
~100x denser than 130 nm and a 1 GHz clock. Average over a full context.

| model | config (banks / heads / words) | 130 nm @ 50 MHz | ~modern node @ 1 GHz |
|---|---|---|---|
| stories260K, 8-bit | 64 / 8 / 1 | 12,900 tok/s, 25 mm² | ~258,000 tok/s, ~0.3 mm² |
| stories15M, 4-bit | 512 / 6 / 2 | 4,100 tok/s, 209 mm² | ~82,000 tok/s, ~2 mm² |
| stories110M, 4-bit | 512 / 12 / 4 | 720 tok/s, 1,595 mm² | ~14,000 tok/s, ~16 mm² |
| Llama-1B shape, 4-bit, 2k context | 1,024 / 32 / 8 | 211 tok/s, 9,145 mm² | ~4,200 tok/s, ~92 mm² |

For the 1B shape, ~81% of the area is the weight ROM and ~17% the KV cache;
the compute logic is ~2%.

## Known limits / next steps

- Past ~1,000 banks the big models are limited by attention over past positions
  (2 cycles per position per layer) and by 8-lane normalization/SiLU; the next
  knobs are several positions per cycle (KV cache banked by position) and wider
  vector lanes.
- Weights are stored in 8-bit lanes in the RTL; the 4-bit projections assume
  packing two weights per byte (not implemented yet).
- The RTL pads every matrix to a multiple of the bank count; the projections
  count only real weights (a ROM generator would not build all-zero lanes).
- Memories are modelled with combinational reads (see the tape-out plan).
