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
