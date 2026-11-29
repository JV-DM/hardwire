# hardwire

**Compile neural-network weights into a hardwired chip design.**

Give it a trained model and it gives you back a verified, place-and-routed
chip layout (GDSII) in the open IHP SG13G2 130 nm process. It also gives you a
ready-to-submit [Tiny Tapeout](https://tinytapeout.com) project. The weights
are not loaded from memory: in the parallel architecture each weight becomes a
fixed pattern of adders, zero weights produce no hardware, and there are no
multipliers. In the folded architecture they sit in a hardwired ROM.

```
model.onnx / weights.npz
   │  1. import      ONNX graph or weight file → chain of dense layers
   │                 (conv, batch-norm, pooling, scaling folded exactly)
   │  2. quantize    int8 activations, 2–8 bit weights, auto-searched for the
   │                 cheapest setting within an accuracy tolerance
   │                 (+ optional quantization-aware fine-tuning)
   │  3. generate    Verilog: "parallel" (fully hardwired) or "folded" (ROM + 1 MAC)
   │  4. verify      bit-exact simulation vs. the integer reference model
   │  5. layout      Yosys → OpenROAD (place, clock tree, route) → KLayout GDS
   │  6. re-verify   gate-level simulation of the *routed* netlist + measured power
   ▼  7. package     Tiny Tapeout project (info.yaml, src/, cocotb test, docs)
build/
```

## Quick start

```bash
pip install numpy onnx klayout          # + iverilog, yosys, openroad for steps 4–6
python -m hardwire model.onnx -o build \
    --calib calib_x.npy --eval-x test_x.npy --eval-y test_y.npy \
    --train-x train_x.npy --train-y train_y.npy \   # optional: enables fine-tuning
    --layout --baseline
```

Outputs in `build/`:

| path | what |
|---|---|
| `REPORT.md`, `report.json` | accuracy, architecture, verification, area, timing, power, energy/inference |
| `rtl/hw_core.v` | the model as hardware (standard core interface) |
| `rtl/project.v` | Tiny Tapeout pin wrapper |
| `verify/` | testbenches, golden vectors, simulation logs |
| `layout/*.gds` | the final chip layout |
| `layout/pnr/` | routed DEF/ODB, timing reports |
| `tinytapeout/` | complete project: push to GitHub, Tiny Tapeout CI hardens and submits it |
| `qmodel.npz` | the exact integer model the chip implements |

## Supported models

* **ONNX**: Gemm, MatMul, Conv (2-D, stride/pad/dilation/group), Relu,
  BatchNormalization, AveragePool, GlobalAveragePool, Add/Sub/Mul/Div by
  constants, Flatten, Reshape, Dropout, Softmax (dropped, since argmax is
  unchanged). Sequential (single-chain) networks.
* **Weight files**: `.npz` with `W0, b0, W1, b1, …` or a PyTorch
  `state_dict` (`*.weight`/`*.bias`) of an MLP, with ReLU between layers.

Every run of linear operations between two ReLUs is folded into one layer,
so the chip never computes anything twice.

**Not yet supported:** residual connections, attention/transformers, softmax
inside the network, max-pooling, recurrent layers. Unsupported operators fail
with a clear message instead of producing wrong hardware.

## Two architectures

| | parallel | folded |
|---|---|---|
| weights | fixed shift-and-add wiring (canonical signed digits) | hardwired ROM (pure logic, like a mask ROM) |
| compute | every neuron at once, fully pipelined | one multiply-accumulate unit |
| throughput | 1 inference / clock | 1 / (nonzero weights + 2·neurons) clocks |
| area | ∝ nonzero weights × bits | ∝ ROM bits, much smaller |

`--arch auto` picks parallel when it fits `--area-budget`.

## Arithmetic contract

Identical in Python (`QModel.forward_int`) and in Verilog:

```
acc_j = b_j + Σ_i w_ji · x_i                        (exact, sized from value ranges)
y_j   = clamp((acc_j · M_j + 2^(S_j-1)) >> S_j, lo, 127)   lo = 0 after ReLU, else -128
class = first argmax of the last layer's accumulators
```

`--requant shift` chooses per-neuron weight scales so that `M_j = 1`
(requantization becomes a wire shift).

## Chip interface (Tiny Tapeout)

| pin | function |
|---|---|
| `ui[7:0]` | input byte (int8) |
| `uio[0]` LOAD | while high, one byte is shifted in per clock (x[0] first) |
| `uio[1]` START | rising edge starts inference |
| `uo[7:0]` | predicted class |
| `uio[6]` BUSY, `uio[7]` DONE | status |

## Results (examples/train_digits.py, IHP SG13G2 130 nm, 50 MHz target)

| model | weights | chip accuracy (float) | logic area | Tiny Tapeout | energy / inference* |
|---|---|---|---|---|---|
| 16→8→4 digits (0–3), plain rounding | 4-bit | 96.3% (96.8%) | 95.8k µm² | 3×2 tiles | 0.87 nJ |
| same, quantization-aware fine-tuned | 3-bit | 95.8% (96.8%) | 62.5k µm² | 2×2 tiles | 0.58 nJ |
| 64→16→10 digits (0–9), fine-tuned | 4-bit | 96.9% (96.7%) | verified in simulation | — | — |

\* measured from gate-level simulation of the routed netlist on real test
inputs, including shifting the inputs in over 8 pins. Both tiny chips: 0 DRC
violations, timing met with >11 ns slack, routed netlist bit-exact on 100
vectors. For the same model, a folded design with weights in a hardwired ROM
synthesizes to 21.9k µm² versus 151.6k µm² when the weights sit in
programmable flip-flops (an SRAM-based design would narrow that gap).

## Tests

```bash
python tests/test_frontend_onnx.py      # CNN import == onnxruntime (1e-7)
python tests/test_random_models.py 30   # 30 random nets × 3 architectures, bit-exact
```

## Tools used

Icarus Verilog, Yosys, OpenROAD, KLayout, and the IHP SG13G2 open PDK
(standard-cell files in `pdk/`, Apache-2.0). Set `$YOSYS` and `$OPENROAD` if
they are not on `PATH`. The Tiny Tapeout CI re-runs physical design with its
own LibreLane flow, so the local layout is a preview of what you'll get, not
the submission itself.

---

# Running a whole LLM: `hardwire.llm`

The same idea scaled to a transformer: a complete Llama-architecture
language model (Karpathy's `stories260K`: 260K parameters, 5 layers, 8 heads,
grouped-query attention, RoPE, SwiGLU, 512-token vocabulary) compiled into a
chip that generates text token by token.

```bash
python -m hardwire.llm.run_chip stories260K.bin tok512.bin -o build_llm --prompt "Once" --steps 200
```

A network this size doesn't fit as one adder tree per weight, so the LLM chip
is a small hardwired engine:

| block | contents | in silicon |
|---|---|---|
| weight ROM | all 260K weights, int8, 2.08 Mbit | mask ROM (fixed at manufacture) |
| program ROM | 74 macro-instructions per token | mask ROM |
| tables | requant constants, RMSNorm gains, RoPE cos/sin, SiLU, exp2, 1/√x | ROM |
| compute core | 8 MAC lanes, RMSNorm unit, RoPE rotator, softmax (exp2 LUT + exact integer divider), SiLU·gate unit, argmax | logic |
| KV cache | 5 layers × 512 positions × 32 × 12-bit, K and V | SRAM |
| activations | residual stream (64 × 20 bit) + scratch vectors (12 bit) | registers |

Integer arithmetic (`llm/intmodel.py`): int8 weights per row, 12-bit
activations with static calibrated scales, 20-bit residual stream; RMSNorm
via normalize + 1024-entry 1/√x table; softmax via exp2 table and one exact
reciprocal per head; SiLU via a 1024-entry table.

### Verification

* float reference (`llm/model.py`) reproduces llama2.c's `run.c` output exactly
* integer model vs float: 98.8 % top-1 agreement (teacher-forced, unseen prompts)
* **RTL simulation of the whole chip generates text bit-exactly**: every
  token *and* every winning logit value matches the integer golden model
  (200 tokens from BOS, 150 tokens for each of two prompts: 0 mismatches)
* speed: 36.7k cycles for the first token, 52.6k at position 200
  (≈ 950–1,350 tokens/s at 50 MHz)

Sample, generated by the simulated chip from an empty prompt:

> Once upon a time, there was a little girl named Lily. She loved to play
> outside in the park. One day, she saw a big, red ball. She wanted to play
> with it, but it was too high. She asked her mom, "Can I play with the ball?"
> Her mom said, "Yes, it's time to go home." …

### Physical estimate (IHP SG13G2 130 nm)

| block | size | area |
|---|---|---|
| compute core (synthesized, placed, buffered) | 183k cells incl. 13k flip-flops | 2.3 mm² cells (3.0 mm² after buffering) |
| KV cache SRAM | 1.97 Mbit | ≈ 7.4 mm² (IHP SRAM macros, 3.75 µm²/bit) |
| weight ROM | 2.08 Mbit | ≈ 2.5–3 mm² as mask ROM (estimate: there is no open ROM compiler for this process) |
| other tables (requant, SiLU, RoPE) | 0.25 Mbit | ≈ 0.3–0.4 mm² as ROM |

* placed core timing: 34.6 ns worst path → ~29 MHz as is, ≈ **640 tokens/s**
  (44.9k cycles/token average over 200 tokens). The long paths are single-cycle
  multiply chains (dot product → requantization, RMSNorm scaling); pipelining
  them is the next step toward 50–100 MHz.
* the KV cache, not the weights, dominates area at 512-token context.
  Halving the context halves it.
* the memories are not laid out here (macro placement for this size is beyond
  this environment), so there is no full-chip GDS for the LLM yet.

Test: `python tests/test_llm_chip.py stories260K.bin tok512.bin` (bit-exact chip run).

---

# Shrinking fully hardwired models: low-bit weights + shared partial sums

`hardwire.cse` finds sums that several outputs share and builds each one once;
`hardwire.llm.qat` trains models to ternary / int4 weights by self-distillation.
Measured with real synthesis on stories260K (details:
[results/hardwired_llm_area_study.md](results/hardwired_llm_area_study.md)):

| weights | perplexity (original 2.61) | same 64x64 matrix, plain → shared sums | whole transformer, fully hardwired (est.) |
|---|---|---|---|
| int8 | 2.61 | 6.90 → 4.08 mm² | ~385 → ~190 mm² |
| int4 (trained) | 2.70 | 2.61 → 1.77 mm² | ~145 → ~85 mm² |
| ternary (trained) | 3.22 | 1.06 → 0.80 mm² | ~61 → ~41 mm² |

```bash
python -m hardwire.llm.qat stories260K.bin corpus_ids.txt stories260K_int4.bin --bits 4 --steps 3000
python -m hardwire.llm.run_chip stories260K_int4.bin tok512.bin --wbits 4 --steps 200
python tests/test_cse.py
```

---

# Scaling up: banked weight ROM + parallel attention + planner

The LLM engine scales with five knobs (weight-ROM banks, attention heads in
parallel, words per head per cycle, past positions per cycle, activation rows
per cycle) and stores low-bit weights packed at 2/4/8 bits; `hardwire.llm.planner` predicts cycles per
token exactly (it matches RTL simulation cycle for cycle) and area from
synthesized units, for any Llama-shaped model or preset. Details and
projections up to a 1B-parameter shape:
[results/scalable_engine.md](results/scalable_engine.md).

```bash
python -m hardwire.llm.run_chip stories260K.bin tok512.bin --banks 32 --heads 8 --ppc 8 --rows 4 --steps 200
python -m hardwire.llm.planner llama-1B --context 2048 --wbits 4 --clock-mhz 1000
python tests/test_llm_chip.py stories260K.bin tok512.bin
```

---

# Mask-ROM generator (IHP SG13G2)

`hardwire.rom` generates the weight memories as via-programmed 1T mask-ROM hard macros
(0.39 µm² cell, 0.56 µm²/bit with periphery), DRC-clean under IHP's KLayout deck and
LVS-matched, with read timing from transistor-level simulation of the IHP PSP models.
The engine's weight ROMs are synchronous with address lookahead (no wait states), and the
whole LLM simulates bit-exact on the generated banks. Details:
[results/mask_rom.md](results/mask_rom.md).

```bash
python -m hardwire.llm.run_chip stories260K.bin tok512.bin --banks 8 --heads 8 --steps 24 --mask-rom
python tests/test_rom.py
tools/rom_signoff.sh drc macro.gds TOP report.lyrdb
```
