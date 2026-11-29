# Scalable LLM engine: banked weight ROM + parallel attention

The engine has five parallelism knobs plus packed low-bit weights, chosen per
model by the planner
(`python -m hardwire.llm.planner <model.bin or preset> --clock-mhz 50`):

| knob | what it does | silicon cost (synthesized, SG13G2) |
|---|---|---|
| banks (NB) | the weight ROM is split into NB banks, each with its own multiply-accumulate unit; NB matrix rows per cycle | 0.14 mm² per bank (+0.058 mm² per extra row R) |
| heads (AP) | attention heads processed at the same time | 0.29 mm² per head unit |
| words per cycle (WPC) | 8-value words of each head handled per cycle (head sizes above 8) | scales the head unit |
| positions per cycle (PPC) | past positions scored per cycle; the KV cache is banked by position | scales the head unit |
| rows per cycle (R) | 8·R activation values per cycle: matvec lanes, embedding, RMSNorm, SiLU, RoPE | 1.41 mm² per extra 8-lane vector slice (upper bound, see below) |
| packed weights | layer weights stored at 2, 4 or 8 bits per weight in the ROM; classifier/embedding stays int8 in its own ROM | ROM shrinks 2x (int4) or 4x (ternary) |

All configurations use the same integer arithmetic, so every one of them is
checked bit-exactly against the same golden model.

## Verified in RTL simulation (bit-exact, every token and logit)

| model | weights | banks | heads | words | positions | rows | cycles per token |
|---|---|---|---|---|---|---|---|
| stories260K | int8 | 1 | 1 | 1 | 1 | 1 | 35,433 |
| stories260K | int8 | 8 | 8 | 1 | 1 | 1 | 4,974 |
| stories260K | int8 | 64 | 8 | 1 | 4 | 1 | 1,346 |
| stories260K | int8 | 32 | 8 | 1 | 8 | 4 | **766** |
| stories260K | int8 | 4 | 2 | 1 | 2 | 3 | 4,291 |
| stories260K | int4 (4-bit lanes) | 16 | 8 | 1 | 2 | 2 | 1,653 |
| stories260K | ternary (2-bit lanes) | 8 | 4 | 1 | 8 | 8 | 1,155 |
| random Llama, head size 16 | int8 | 8 | 4 | 2 | 8 | 8 | 377 |
| random Llama, head size 16 | int8 | 1 | 1 | 1 | 1 | 1 | 12,662 |

The original single-lane engine needed ~38,600 cycles per token on stories260K;
the 32/8/1/8/4 configuration is **50x faster** (765 cycles → ~65,000 tok/s at 50 MHz).
The planner's cycle model matches the simulation **exactly, on every token**,
in all configurations.

## Area model

Measured (Yosys + ABC, IHP SG13G2, before place and route): minimum core
3.77 mm²; bank unit 0.14 mm², 0.31 mm² with 4 rows; head unit 0.29 mm²; one
extra 8-lane vector slice 1.41 mm². The vector slice is synthesized with full
64-bit intermediate products and is an upper bound; narrowing those widths is
an easy later saving.
Assumed: mask ROM 1.5 µm²/bit (no open ROM compiler for SG13G2); KV cache in
IHP SRAM macros at 3.75 µm²/bit (from the macro LEF).

## Projections (planner, 130 nm @ 50 MHz, average over a full context)

Same logic budget as the previous engine (banks + heads + words only) vs the
new knobs, and the knee of the new Pareto front (80% of the fastest point):

| model | previous engine | new knobs, same logic area | knee of the new front |
|---|---|---|---|
| stories260K, int8 | 13,000 tok/s (64/8/1), 25 mm² | 17,900 tok/s (8/8/1, PPC 2, R 4), 25 mm² | 74,700 tok/s (64/8/1, PPC 16, R 8), 96 mm² |
| stories15M, int4 | 4,100 tok/s, 264 mm² | 8,300 tok/s (64/6/2, PPC 8, R 8), 262 mm² | 25,200 tok/s (512/6/6, PPC 16, R 8), 646 mm² |
| stories110M, int4 | 720 tok/s, 1,742 mm² | 1,190 tok/s (64/4/8, PPC 4, R 8), 1,740 mm² | 5,600 tok/s (1024/12/8, PPC 8, R 8), 2,448 mm² |
| Llama-1B shape, int4, 2k ctx | 212 tok/s, 10,721 mm² | 323 tok/s (256/32/4, R 8), 10,690 mm² | 1,900 tok/s (4096/32/8, PPC 8, R 8), 13,334 mm² |

Highest speed reachable (any area): 3.6x to 5.7x the previous engine's ceiling
(stories260K 89,000 vs 13,800 tok/s; Llama-1B shape 2,300 vs 400 tok/s).

Areas are higher than in the previous version of this table because the
classifier/embedding is now counted at 8 bits (it lives in its own int8 ROM);
for the 1B shape that is 2.1 Gbit of the 6 Gbit ROM. ROM remains most of the
area for big models; the next lever there is a smaller or shared classifier
and denser ROM (modern node, or off-die weights for the biggest layers).

## Known limits / next steps

- The RTL pads every matrix to a multiple of the bank count; the projections
  count only real weights (a ROM generator would not build all-zero lanes).
- Memories are modelled with combinational reads; real ROM/SRAM timing,
  a ROM generator, the activation buffer in SRAM and pipelining are the next
  phase (see the tape-out plan).
- The vector slice area is an upper bound (64-bit intermediates).
