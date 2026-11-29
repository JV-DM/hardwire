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
| `--max-die` | largest die, mm² (the reticle limit is about 858) | 800 |
| `--link` | `package` (dies in one package), `board` (chips on a board) or `cards` (cards in a server) | `board` |
| `--objective` | per-die engine size: `balanced` (smallest that reaches 80% of the fastest), `fastest`, `smallest` | `balanced` |
| `--logic-fraction` | share of each die kept for compute when packing weights | 0.25 |
| `-o DIR` | write `plan.md` and `plan.json` | |

## Example: Kimi K2 (1 trillion parameters)

```bash
hardwire plan kimi-k2 --node n3 --wbits 2 --context 4096 --users 16
```

| | |
|---|---|
| Dies | 34 |
| Total silicon | 20,445 mm² (largest die 615 mm²) |
| Area split | weights ROM 18,602 mm² · KV cache 1,105 mm² · logic 465 mm² · I/O 272 mm² |
| Speed, one user | 1,342 tokens/s |
| Total with 16 users | about 21,500 tokens/s (ceiling about 31,500 when every die is busy) |

The same model with int4 weights on 5 nm needs 77 dies; Llama-3.1-8B on 7 nm needs 2.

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
| Mixture-of-experts and latent attention (MLA) cycles | the same per-operation costs, but the generated engine does not implement these layers yet: **estimate** |
| 130 nm areas | measured: mask-ROM generator (0.56 µm²/bit), IHP SRAM macro (3.75 µm²/bit), synthesized engine units |
| 28 / 7 / 5 / 3 nm areas and clocks | **estimates**, written out in `NODES` in `hardwire/llm/multichip.py` |
| Expert routing | assumed balanced (each expert die gets its share of the active experts) |
| Links | latency and bandwidth per hop from `LINKS` in `multichip.py` |
| Power, cost | not modeled yet |

## Single-chip planner

For a model that fits one die, `python -m hardwire.llm.planner MODEL` lists every engine size
on the speed–area Pareto front. `hardwire chip` uses it to pick a size automatically.
