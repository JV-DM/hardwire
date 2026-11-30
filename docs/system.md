# Multi-die systems: `hardwire system`

A model too big for one die runs on several. Each die is a complete chip of its own: the
generated engine, the mask ROM holding its share of the weights, and the KV cache of its
attention layers. `hardwire plan` decides how to cut the model ([planning.md](planning.md));
`hardwire system` builds the dies and checks that, together, they compute exactly what the
integer model computes.

```bash
# small models: build every die, simulate them together in RTL, check every token
hardwire system stories260K.bin tok512.bin -o sys --dies 3
hardwire system kimi_small.npz tok512.bin -o sys --node ihp130 --max-die-mm2 40

# models too big for RTL simulation (Kimi K2): emulate the system
hardwire system kimi_k2_dir tok.bin -o sys --node n3 --wbits 2 --emulate --steps 32 \
    --scales kimi_scales.json --cache-experts 64
```

## How a model is cut

A die runs a list of work items, in order:

| item | what the die does |
|---|---|
| embedding | looks up the token's row (first die) |
| attention of layer l | norm, attention, adds the result to the residual; keeps that layer's KV cache |
| FFN of layer l | norm, dense FFN or mixture-of-experts layer, adds to the residual |
| experts a..b of layer l | a mixture-of-experts layer can be spread over several dies, each holding a contiguous range of experts |
| classifier rows a..b | the output layer can be spread over several dies too |
| embedding rows a..b | a large embedding table too: the die holding the token's row writes x, the others pass it on |

Between two dies travel only:

- the residual x (dim × 20 bits);
- when a split layer continues on the next die, the normalized input of that layer, so the next
  die does not normalize the already-updated residual again (dim × 12 bits);
- when the classifier continues, the final-normalized x and the best logit and token so far.

Weights never move.

**Split expert layers.** Every die that holds part of an expert layer computes the router itself:
the router matrix is small (experts × dim), and every die gets the same answer. Each die then runs
only the chosen experts it holds. The others cost one cycle per skipped instruction. The chosen
experts are always added to the residual in ascending expert order, on one die or on many, so a
split layer gives exactly the same result as an unsplit one. Shared experts run on the first part.

**Split classifier.** Each part computes its rows' logits and keeps the best together with the one
it received. Ties go to the lowest token id, as on a single die.

## What is checked

`tests/test_system.py` builds systems of 3 to 5 dies. They cover dense models, Kimi-K2- and
DeepSeek-V3-shaped models with expert layers split unevenly, a classifier split over three dies,
an embedding split over two, dies with different engine sizes, and ternary weights. For each system it checks three things:

1. **Bit-exact.** All dies are generated as separate RTL modules, wired together and simulated
   with Verilator. Every token and logit equals the integer model's.
2. **Cycle-exact.** Every die's cycle count per token equals the instruction-level cycle model,
   `system.program_cycles`. That model reads the die's own program and accounts for skipped
   expert slots.
3. **Emulator agrees.** `--emulate` (integer model plus cycle model) gives the same tokens and
   the same cycles as the RTL.

## Simulating a 1-trillion-parameter model

An RTL simulation of Kimi K2 is out of reach on any computer: it would need its 2 Tbit of ROM
contents loaded into the simulator. What scales is the emulator. It is exact by construction,
because:

- the integer model is the definition the RTL is checked against;
- the cycle model is the one checked against the RTL;
- both are checked on every feature Kimi K2 uses: latent attention, leading dense layers, sigmoid
  routing with selection bias, shared experts, split expert layers, YaRN rotary, fp8 checkpoints.

What makes it fit in an ordinary machine:

| step | how it scales |
|---|---|
| `hardwire convert HF_DIR kimi_dir` | streams the checkpoint (fp8, bf16, …) into a model directory, one layer and one expert at a time; nothing holds the whole model |
| model directory | one memory-mapped `.npy` per layer (experts: one file per layer); only what is used is read |
| calibration | float forward passes that keep only running maxima; `--scales` saves them for later runs |
| integer model | quantizes a layer, and inside it an expert, the first time it is used; `--cache-experts` bounds memory |
| die programs | compiled without packing ROM images (`dry`): only the program and memory sizes |
| per token | reads only the active weights (about 32B for Kimi K2), through BLAS |

Measured here on a 0.5B-parameter Kimi-K2-shaped model, split over 5 dies at 130 nm: peak memory
150 MB and 0.6 s per emulated token. For Kimi K2 itself, the inputs are about 1 TB for the fp8
checkpoint and 2 TB for the fp16 model directory (or 4 TB in fp32). Expect minutes per token on
a large CPU server.
