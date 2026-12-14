# Planning big models: `hardwire plan`

`hardwire plan` answers four questions for any model: how many chips, how big each is, how
fast the system runs, and where the area goes. It needs only the model's shape, not its
weights, so it runs in about a second even for a 1-trillion-parameter model.

```bash
hardwire plan MODEL [--node n5] [--wbits 4] [--context 4096] [--users 1] [-o plan_dir]
```

`MODEL` is one of:

- a preset: `stories260K`, `stories15M`, `stories110M`, `llama-3.2-1b`, `llama-3.2-3b`,
  `llama-3.1-8b`, `llama-3.1-70b`, `llama-3.1-405b`, `mixtral-8x7b`, `deepseek-v3`, `kimi-k2`;
- a Hugging Face `config.json` (Llama, Mistral, Qwen, Mixtral, Qwen-MoE, DeepSeek-V3 and
  Kimi K2 families);
- a llama2.c `.bin` file.

## Options

| option | meaning | default |
|---|---|---|
| `--node` | process: `ihp130` (measured), `n28`, `n7`, `n5`, `n3` (estimates) | `n5` |
| `--wbits` | weight bits: 2 (ternary), 4 or 8 | 4 |
| `--head-bits` | bits of the embedding and classifier tables | 8 |
| `--kv-bits` | bits per KV-cache value | 12 |
| `--context` | tokens each user can keep in context | model's, at most 4096 |
| `--users` | users served at the same time (each needs its own KV cache) | 1 |
| `--kv-mem` | where the KV cache lives: `sram` on the dies, or `hbm` in HBM stacks beside them (see below) | `sram` |
| `--max-die` | largest die, mm² (the reticle limit is about 858) | 800 |
| `--link` | `package` (dies in one package), `board` (chips on a board) or `cards` (cards in a server) | `board` |
| `--objective` | per-die engine size: `balanced` (smallest that reaches 80% of the fastest), `fastest`, `smallest` | `balanced` |
| `--logic-fraction` | share of each die kept for compute when packing weights | 0.25 |
| `--wafer` | wafer-scale: put every region on one 300 mm wafer (see below) | off |
| `--defect-density` | defects per cm² for the yield estimates | node's |
| `-o DIR` | write `plan.md`, `plan.json` (and `wafer.svg` with `--wafer`) | |
| `--window W` | what-if: sliding-window attention of W positions (only valid for a model trained with it; models that have windows bring their own) | off |
| `--global-every K` | with `--window`: every K-th layer keeps full attention (Gemma 3: 6, gpt-oss: 2) | 0 (all windowed) |

## Example: Kimi K2 (1 trillion parameters)

```bash
hardwire plan kimi-k2 --node n3 --wbits 2 --context 4096 --users 16
```

| | |
|---|---|
| Dies | 34 |
| Total silicon | 20,733 mm² (largest die 628 mm²) |
| Speed, one user | 2,282 tokens/s |
| Total with 16 users | about 36,500 tokens/s (ceiling about 64,700 when every die is busy) |

The same model with int4 weights on 5 nm needs 77 dies; Llama-3.1-8B on 7 nm needs 2.

## Long context with sliding windows

A layer with a sliding window attends only to the last W positions, so its KV cache is a ring of W
entries whatever the context length, and its attention work per token stops growing at W. Models
built this way keep a few full-attention layers for long-range recall (Gemma 3: one in six;
gpt-oss: every other layer). For a 1M-token context this is the difference between the KV cache
dominating the silicon and being a small part of it. Kimi K2 itself has no windows, so this is a
what-if for a model of the same size trained with them (ternary, 3 nm, one user):

| attention | dies | silicon | tokens/s | power (1 user) |
|---|---|---|---|---|
| full attention in every layer | 62 | 47,471 mm² | 508 | 428 W |
| 4,096-token windows, every 6th layer full | 40 | 24,896 mm² | 1,440 | 225 W |

```bash
hardwire plan kimi-k2 --node n3 --wbits 2 --context 1048576 --window 4096 --global-every 6
```

## Many long-context users: KV cache in HBM

With the cache on the dies, every user adds a full copy of it. At 1M tokens that is about 53 GB of
SRAM per user for Kimi K2, roughly 23 more chips each.

`--kv-mem hbm` keeps the cache in HBM3E stacks next to the dies that hold attention layers
(36 GB and about 1.2 TB/s per stack). The dies then hold only weights, so there are fewer of
them. Each die gets enough stacks to hold its share of every user's cache and to read one user's
share in about the time its own compute takes. It takes at most 6 stacks: the PHY area sits at
the die's edge.

Kimi K2, ternary, 1M-token context, 3 nm:

| | on-chip cache, 1 user | on-chip cache, 4 users | HBM cache, 32 users |
|---|---|---|---|
| dies | 62 | 151 | 35 (+204 HBM stacks) |
| tokens/s per user | 508 | 409 | 204 |
| tokens/s in all | 508 | 1,637 | 4,186 |
| power, all busy | 3.3 kW | 5.6 kW | 4.7 kW |

- **Per user**, the on-chip cache is faster: SRAM beside the engine beats any HBM stack.
- **Across many users**, HBM wins: 32 users fit in the same 35 dies and their stacks.
- **Cost:** the stacks come to about $95k per system at $13/GB, plus a 2.5D package per die
  (about $900 each).
- **Estimates:** the PHY area per stack (12 mm²), read energy (4 pJ/bit), package cost and HBM
  price are all estimates.

## Good dies and ROM ECC

Each plan reports the share of good dies (Poisson yield at the node's defect density), with and
without ECC on the weight ROM (`hardwire.rom`, `ecc=True`).
- ECC adds 12.5% to the ROM area.
- The estimate assumes it corrects 60% of the defects that land in a ROM array: the single-cell
  and single-bitline ones. Wordline and decoder defects still kill a die until spare rows exist.
- Kimi K2 at 1M tokens: 47% → 55% at 3 nm, 60% → 69% at 7 nm.

## Wafer-scale: the whole model on one wafer

```bash
hardwire plan kimi-k2 --node n3 --wbits 2 --wafer -o kimi_wafer
```

Instead of cutting the wafer into separate chips and wiring them together again on boards,
the wafer stays whole. Each region is one reticle field (26 × 33 mm), and neighbouring
regions are joined by wires drawn across the scribe lines between fields. Cerebras builds its
wafer-scale processors this way with TSMC. Links become nearly free: about 2 ns and
0.15 pJ/bit per hop, against 200 ns and 3 pJ/bit for chips on a board.

| result for Kimi K2, ternary, 3 nm | |
|---|---|
| Regions | 36 of the 64 fields that fit on a 300 mm wafer |
| Speed | about 3,500 tokens/s for one user (2,300 as 32 separate chips on boards) |
| Power (estimate) | about 190 W for one user, about 400 W with every region busy |
| Expected defects | about 22 per wafer, almost all repaired |
| Estimated good wafers | about 78% |

### What wafer mode changes

- **One base layout.** Every field is exposed with the same reticle set, so every region gets
  the same engine and the same footprint. Only the weight via layer differs per region, which
  means one weight-via reticle per region (36 for Kimi K2).
- **ECC on every ROM word.** Every 64-bit ROM word carries 8 check bits (SECDED). The 72 bits
  of each codeword sit in 72 different ROM sub-arrays, so a defect that destroys a whole
  sub-array costs at most one bit per codeword, and that bit is corrected. This adds 12.5%
  to the ROM, which is why Kimi K2 needs 36 regions here instead of 32.
- **Spares for the logic:** one spare multiply-accumulate unit per 16 banks, one spare
  attention unit per region, and the usual row and column repair in the SRAM.
- **Yield estimate.** A wafer fails only from defects nothing can repair: two defects in the
  same 72-sub-array ECC group, or a defect in the 1% of each region with no redundancy
  (the sequencer and link control). Defect densities follow TSMC's published figures
  (about 0.1 per cm² at 5 nm).

### When it does not fit

If the regions outnumber the fields, the plan says how many wafers are needed: Kimi K2 with
int4 weights at 5 nm needs two. Fewer weight bits, a smaller node or a shorter context bring
it back to one.

## Power

Every plan now reports an estimated power: energy per token (multiply-accumulates, ROM bits
read, KV-cache reads, vector work and link traffic) times tokens per second, plus leakage
over all the silicon. The per-operation energies in `ENERGY` (`multichip.py`) are
order-of-magnitude values: 130 nm ROM reads come from our bitline simulation, and the rest is
scaled from published 45 nm figures, doubled for clock tree, control and wires. Treat the
result as ±3×.

## How the split works

1. The model is cut into blocks in execution order: embedding, then attention and
   feed-forward (or mixture-of-experts) for each layer, then the classifier.
2. Blocks fill a die until its memory budget is used. A block that does not fit in the space
   left is split: a mixture-of-experts layer into groups of experts, anything else into
   groups of matrix rows. The parts of a split block run in parallel on their dies.
3. Each die gets its own engine, sized for the work it holds, in the area left after its
   ROM and KV cache.
4. One token is walked through the system to count compute time and link hops.

## What is measured and what is assumed

| quantity | source |
|---|---|
| Cycles per token on each die | the engine's exact cycle model. It matches RTL simulation cycle for cycle on dense Llama layers, and `tests/test_multichip.py` checks this on 5,184 configurations |
| Mixture-of-experts cycles | exact for the generated engine on one die (tested against RTL simulation); expert groups split across dies assume balanced routing |
| Latent attention (MLA) cycles | exact for the generated engine on one die (tested against RTL simulation, `tests/test_mla_chip.py`) |
| 130 nm areas | measured: mask-ROM generator (0.56 µm²/bit), IHP SRAM macro (3.75 µm²/bit), synthesized engine units |
| 28 / 7 / 5 / 3 nm areas and clocks | **estimates**, written out in `NODES` in `hardwire/llm/multichip.py` |
| Expert routing | assumed balanced (each expert die gets its share of the active experts) |
| Links | latency and bandwidth per hop from `LINKS` in `multichip.py` |
| Power | estimate, ±3× (see Power above) |
| Wafer yield | Poisson defect model with the repair scheme above; defect densities from TSMC's published figures |
| Cost | not modeled yet |

## Single-chip planner

For a model that fits one die, `python -m hardwire.llm.planner MODEL` lists every engine size
on the speed–area Pareto front. `hardwire chip` uses it to pick a size automatically.
