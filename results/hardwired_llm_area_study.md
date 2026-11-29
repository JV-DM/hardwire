# Fully hardwired stories260K: how small can it get?

Question: if **every weight** of the transformer is a fixed circuit (no ROM, no
multipliers, a whole matrix computed at once), how much silicon does it take,
and how much do low-bit weights and shared partial sums save?

Model: Karpathy's stories260K (Llama architecture, 5 layers, 226,560 weights in
the transformer matrices; embedding/classifier not included). Process: IHP
SG13G2 130 nm. Area = real Yosys + ABC synthesis to SG13G2 standard cells
(area-optimized, ripple-carry adders), before place and route.

## Quality (200 held-out stories, never seen in training)

| weights | how | perplexity (lower is better) | top-1 agreement with original, chip arithmetic |
|---|---|---|---|
| float (original) | - | 2.61 | - |
| int8 | rounding | 2.61 | 98.7% |
| int4 | quantization-aware training | 2.70 | 93.0% |
| ternary (-1/0/+1) | rounding only | 312 | - |
| ternary | quantization-aware training | 3.22 | 84.5% |

Training is self-distillation (`hardwire.llm.qat`): the original model writes
4,000 stories (1M tokens) and the low-bit model learns to match its
predictions, so no dataset download is needed. Ternary: 8,000 steps; int4: 3,000.
The ternary model also runs on the LLM engine RTL bit-exactly (120 tokens, 0 mismatches).

## Same block, all variants (layer 0 attention output, 64x64, synthesized)

| weights | plain | shared sums | saving from sharing |
|---|---|---|---|
| int8 | 6.90 mm² | 4.08 mm² | 1.69x |
| int4 | 2.61 mm² | 1.77 mm² | 1.48x |
| ternary | 1.06 mm² | 0.80 mm² | 1.33x |

int8 plain to ternary with shared sums: **8.6x smaller** on the same matrix.

## Ternary layer 0, every matrix synthesized

| group | plain | shared sums |
|---|---|---|
| q, k, v (128x64) | 1.95 mm² | 1.41 mm² |
| attention output (64x64) | 1.06 mm² | 0.80 mm² |
| feed-forward in, w1 + w3 (344x64) | 5.87 mm² | 4.46 mm² |
| feed-forward out (64x172) | 3.62 mm² | 2.31 mm² |
| layer total | 12.5 mm² | 9.0 mm² |

## Whole model (all 5 layers), estimated from adder counts

Adder bits are counted exactly for every matrix; mm² uses the um² per adder bit
measured above for that variant.

| weights | adders, plain | adders, shared | area, plain | area, shared |
|---|---|---|---|---|
| int8 | 555k | ~255k (2.2x fewer, measured on layer 0) | ~385 mm² | ~190 mm² |
| int4 | 246k | 113k | ~145 mm² | ~85 mm² |
| ternary | 139k | 55k | ~61 mm² | ~41 mm² |

## What this says

1. **Low-bit weights are the biggest lever.** Ternary alone is ~6x smaller
   than int8 for the same matrix; int4 ~2.6x.
2. **Shared partial sums remove about half the adders** (2.0-2.4x fewer), but
   real gate area drops 1.3-1.7x, because synthesis already merges some
   identical bit-level logic in the plain version. The saving is larger for
   wider weights (int8 1.69x, ternary 1.33x).
3. **Quality is the limit at this size.** int4 is nearly lossless; ternary
   costs about 23% perplexity on a model this small (BitNet-style ternary
   models are reported to work better at larger sizes; not tested here).
4. Fully hardwired stories260K goes from ~385 mm² (int8) to ~85 mm² (int4) or
   ~41 mm² (ternary) in 130 nm.
