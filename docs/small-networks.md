# Small networks: `hardwire net`

For small classifier networks hardwire goes all the way to a routed layout and a
[Tiny Tapeout](https://tinytapeout.com) project. In the *parallel* architecture each weight
becomes a fixed pattern of adders: zero weights produce no hardware, and there are no
multipliers. In the *folded* architecture the weights sit in a hardwired ROM next to one
multiply-accumulate unit.

```bash
pip install onnx klayout                 # + iverilog, yosys, openroad for the later steps
hardwire net model.onnx -o build \
    --calib calib_x.npy --eval-x test_x.npy --eval-y test_y.npy \
    --train-x train_x.npy --train-y train_y.npy \
    --layout
```

(`--train-x/--train-y` are optional: they enable quantization-aware fine-tuning.
`examples/train_digits.py` makes a complete example.)

## Steps

```text
model.onnx / weights.npz
   │  1. import      ONNX graph or weight file → chain of dense layers
   │                 (conv, batch-norm, pooling, scaling folded exactly)
   │  2. quantize    int8 activations, 2–8 bit weights, automatically picks the
   │                 cheapest setting within an accuracy tolerance
   │  3. generate    Verilog: "parallel" (fully hardwired) or "folded" (ROM + 1 MAC)
   │  4. verify      bit-exact simulation against the integer reference model
   │  5. layout      Yosys → OpenROAD (place, clock tree, route) → KLayout GDS
   │  6. re-verify   gate-level simulation of the routed netlist + measured power
   ▼  7. package     Tiny Tapeout project (info.yaml, src/, cocotb test, docs)
build/
```

## Outputs

| path | what |
|---|---|
| `REPORT.md`, `report.json` | accuracy, architecture, verification, area, timing, power, energy per inference |
| `rtl/hw_core.v` | the model as hardware |
| `rtl/project.v` | Tiny Tapeout pin wrapper |
| `verify/` | testbenches, golden vectors, simulation logs |
| `layout/*.gds` | the chip layout |
| `tinytapeout/` | complete project: push it to GitHub and Tiny Tapeout's CI hardens and submits it |
| `qmodel.npz` | the exact integer model the chip implements |

## Supported models

- **ONNX:** Gemm, MatMul, Conv (2-D, stride/pad/dilation/group), Relu, BatchNormalization,
  AveragePool, GlobalAveragePool, Add/Sub/Mul/Div by constants, Flatten, Reshape, Dropout,
  and Softmax (dropped, since argmax is unchanged). Single-chain networks only.
- **Weight files:** `.npz` with `W0, b0, W1, b1, …`, or a PyTorch `state_dict` of an MLP.

Not supported: residual connections, attention, max-pooling, recurrent layers. Unsupported
operators stop the build with a clear message.

## Architectures

| | parallel | folded |
|---|---|---|
| weights | fixed shift-and-add wiring | hardwired ROM |
| compute | every neuron at once, pipelined | one multiply-accumulate unit |
| throughput | 1 inference per clock | 1 per (nonzero weights + 2 × neurons) clocks |
| area | grows with nonzero weights × bits | grows with ROM bits; much smaller |

`--arch auto` picks parallel when it fits `--area-budget`.

## Chip pins (Tiny Tapeout)

| pin | function |
|---|---|
| `ui[7:0]` | input byte (int8) |
| `uio[0]` LOAD | while high, one byte is shifted in per clock |
| `uio[1]` START | rising edge starts inference |
| `uo[7:0]` | predicted class |
| `uio[6]` BUSY, `uio[7]` DONE | status |

## Results (IHP SG13G2 130 nm, 50 MHz target)

| model | weights | chip accuracy (float) | logic area | Tiny Tapeout | energy / inference |
|---|---|---|---|---|---|
| 16→8→4 digits | 4-bit | 96.3% (96.8%) | 95.8k µm² | 3×2 tiles | 0.87 nJ |
| same, fine-tuned | 3-bit | 95.8% (96.8%) | 62.5k µm² | 2×2 tiles | 0.58 nJ |

Both chips: 0 DRC violations, timing met with more than 11 ns slack, and the routed netlist
bit-exact on 100 vectors. Energy is measured from gate-level simulation of the routed netlist.
