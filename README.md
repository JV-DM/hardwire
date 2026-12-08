# hardwire

**Turn a trained language model into a chip that runs only that model.**

GPUs spend most of their time and energy moving weights from memory to the compute units, once
for every token they generate. hardwire skips that entirely: it bakes the weights into the
silicon as mask ROM, sitting right next to a small engine generated for that one model. The
chip can't run anything else, but it never has to fetch a weight again.

You hand it a model; it hands you back a plan, Verilog, a laid-out die (GDSII with pad ring and
seal ring), a KiCad board that carries the dies, and a simulation that matches the reference model
bit for bit. It goes from a 260K-parameter toy that fits on a cheap
130 nm shuttle chip all the way to a plan for Kimi K2, a 1-trillion-parameter model, spread over
32 chips or a single wafer.

<p align="center">
  <img src="docs/img/kimi-k2-wafer-plan.png" width="420" alt="Kimi K2 planned on one 300 mm wafer: 36 regions chained together">
  <img src="docs/img/rom-bits-closeup.png" width="420" alt="Close-up of generated mask-ROM layout on IHP 130 nm">
</p>
<p align="center"><sub>Left: Kimi K2 (1T parameters) planned on one 3 nm wafer, a token travels region 0 → 35.
Right: real generated weight ROM on IHP 130 nm, every via is one bit of the model.</sub></p>

> **Status:** a working research compiler, not a product. Everything below 130 nm is an
> estimate and nothing has been fabricated or assembled yet
> (see [What's missing](#whats-missing)). Same idea as [Taalas](https://taalas.com)'
> hardwired Llama chip, but out in the open.

## What it can do

- **Plan any model.** Llama, Mistral, Mixtral, DeepSeek-V3, Kimi K2 or any Hugging Face
  `config.json`: how many chips, how big, how fast, how much power, on 130 nm down to 3 nm,
  on boards or on one wafer.
- **Build a chip.** Generates the engine RTL and the weight ROM for models that fit one chip,
  signs off the ROM layouts with IHP's own DRC/LVS decks, and simulates the chip writing text.
- **Lay out the whole die.** Pad ring, SPI host port, chip-to-chip serial link, SRAM and ROM
  macros, place and route, metal fill, seal ring, then IHP's DRC and LVS on the full chip.
- **Compile the board.** Schematic and routed 4-layer PCB in KiCad, with a USB host bridge,
  power, clocks and the die chain; checked by KiCad's DRC and netlist comparison, with Gerbers,
  drill files, BOM and pick-and-place ready for a PCB house. Firmware and a host program
  included.
- **Build multi-chip systems.** Splits a model across chips (even single layers and the
  vocabulary), simulates the chips together in RTL, and emulates systems too big to simulate.
- **Import real checkpoints.** Hugging Face safetensors, including fp8 releases, streamed layer
  by layer so a 1T model never has to fit in RAM.
- **Handle modern architectures.** Grouped-query attention, mixture of experts (Mixtral and
  DeepSeek/Kimi routing), latent attention (MLA), sliding-window attention, YaRN rotary,
  int8 / int4 / ternary weights.

Every chip it generates is checked token by token against an integer reference model, and the
cycle count is checked against a timing model. That's the whole point: if it says it works, it
was simulated.

## Quick start

```bash
git clone https://github.com/JV-DM/hardwire && cd hardwire
pip install -e .
```

That's all you need for planning:

```bash
hardwire plan llama-3.1-8b --node n7                 # an 8B model on 7 nm
hardwire plan kimi-k2 --node n3 --wbits 2            # 1T parameters, ternary weights, 3 nm
hardwire plan kimi-k2 --node n3 --wbits 2 --wafer    # ...on a single 300 mm wafer
hardwire plan path/to/config.json --node n5          # any Hugging Face model
```

For Kimi K2 at 3 nm the planner lands on 32 chips (about 19,700 mm² of silicon) doing roughly
2,300 tokens/s for one user, or one wafer doing about 3,500 tokens/s at 190–400 W.
[docs/planning.md](docs/planning.md) explains what's measured and what's assumed.

Building an actual chip needs the open-source EDA tools (Verilator, Yosys, KLayout and the IHP
PDK; see [getting started](docs/getting-started.md)). Then, with Karpathy's tiny story model:

```bash
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin

hardwire chip stories260K.bin tok512.bin -o my_chip --wbits 4 --context 128
hardwire run  stories260K.bin tok512.bin --prompt "Once upon a time" --steps 100
```

The first command builds a full chip package in `my_chip/` (Verilog, ROM GDS, timing views,
DRC/LVS reports and a tape-out checklist). The second one lets you watch the simulated chip
write a story.

From there to a die and a board (needs OpenROAD and the
[OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) IHP
platform for the I/O cells and SRAMs, KiCad 7 and Freerouting; see [layout](docs/layout.md) and
[board](docs/board.md)):

```bash
hardwire layout stories260K.bin tok512.bin -o die --platform $ORFS/flow/platforms/ihp-sg13g2
hardwire board die -o board --dies 1                 # KiCad project, Gerbers, BOM, DRC report
hardwire run-board tok512.bin --port /dev/ttyACM0 --prompt "Once upon a time"
hardwire board --plan kimi-k2 --node n3 -o kimi_board   # all 32 Kimi K2 dies on one board
```

<p align="center">
  <img src="docs/img/die-test-chip.png" width="330" alt="Generated die: seal ring, pad ring with bond pads, SRAM and ROM macros, routed core">
  <img src="docs/img/board-2die-top.png" width="500" alt="Generated two-die board, top layer">
</p>
<p align="center"><sub>Left: a flow-test die from <code>hardwire layout</code> (IHP 130 nm, 1.56 mm, DRC clean, LVS match).
Right: a two-die board from <code>hardwire board</code> (routed, 0 DRC violations).</sub></p>

Bigger models:

```bash
hardwire convert path/to/hf_model my_model/ --tokenizer tok.bin   # Hugging Face checkpoint -> hardwire model
hardwire system my_model/ tok.bin -o sys --dies 4                  # multi-chip, simulated in RTL
hardwire system my_model/ tok.bin -o sys --node n3 --emulate       # too big for RTL: emulate it
```

## How it works

```text
checkpoint ─► quantize ─► plan the chips ─► compile each chip ─► generate the engine ─► verify ─► ROM layout + signoff
             (int8/4/      (split layers,    (program + ROM      (Verilog sized       (bit-exact,  (mask ROM, DRC,
              ternary)      experts, vocab)   contents)           per chip)            cycle-exact)  LVS on IHP 130 nm)
```

Each chip is a small instruction-driven engine (matrix-vector units, attention, norms, rotary,
expert routing) plus mask ROM holding its share of the weights and SRAM for the KV cache. The
chips form a chain: a token enters the first chip, the residual vector hops from chip to chip,
and the last chip picks the next token. Only a few kilobytes per token cross between chips; the
weights never move. All chips share one base design and differ only in the via layer that
holds their weights, which keeps the mask cost of a 50-chip system close to that of one chip.

[docs/concepts.md](docs/concepts.md) walks through it in plain language.

## What's missing

The model-to-die-to-board path works end to end in software. What stands between this and a
box you can plug into a computer:

- [x] **Full-chip layout.** `hardwire layout`: pad ring, macros, place and route, fill, seal
      ring, full-chip DRC and LVS on IHP's decks ([layout.md](docs/layout.md)).
- [x] **KV cache as real SRAM macros.** IHP SRAM macros clocked on the falling edge; small
      memories stay flip-flops.
- [x] **Chip-to-chip links (on a board).** A slow 4-lane link for small dies, and a fast
      64-lane link with a forwarded clock for big ones. The fast link is about 2.4 µs per hop
      for Kimi K2 at 1.5 GHz. Long-reach serial links (SerDes, UCIe) between boards are still
      open.
- [x] **Host interface.** An SPI port on every die, a USB host bridge on the board, and a PC
      program (`hardwire run-board`).
- [x] **The board.** `hardwire board`: QFN packages, regulators, oscillators, RP2040 host
      bridge, link headers; routed, DRC-clean, with fab files ([board.md](docs/board.md)).
      `--plan` puts a whole multi-chip system on one board: BGA dies on a snake grid, a
      point-of-load regulator per die, 12 V input, 10 layers.
- [ ] **Timing closure and engine area.** The engine is generated for clarity, not speed or
      area. On a full engine die at 25 MHz (130 nm), about 5,100 endpoints still miss setup
      after the clock tree. Its 4.96 mm² of logic also dwarfs a small model's ROM. Pipelining,
      sharing the wide arithmetic, and a setup-repair pass are next.
- [ ] **Pitch-matched ROM drivers.** The ROM decoders are standard cells beside each array;
      drivers matched to the row pitch would save area.
- [ ] **Enclosure and cooling** for the big multi-chip systems (160–400 W), or a cold plate
      and vertical power for the wafer version.
- [ ] **An OpenAI / llama.cpp style API server** on top of `hardwire run-board`.
- [ ] **Real silicon and a real board.** A first die on an IHP 130 nm shuttle (about €30–85k,
      or free through IHP's open-source runs), packaged, on the generated board. Generated
      footprints should be checked against the parts' datasheets before ordering.
- [ ] **Accuracy on real models.** Ternary and int4 quality hasn't been measured on full-size
      checkpoints yet; better quantization (per-group scales, GPTQ-style rounding) will matter.
- [ ] **More model families.** Qwen (projection biases), Gemma (GeGLU, soft-capping) and
      DeepSeek-V2-Lite style routing are still refused by the converter.

Contributions and ideas on any of these are very welcome; open an issue.

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | installing the tools, getting models, your first build |
| [How it works](docs/concepts.md) | hardwired weights, the engine, ROM, KV cache, multi-chip, in plain language |
| [Building an LLM chip](docs/llm-chip.md) | `hardwire chip` / `run`: options, outputs, MoE, latent attention, sliding windows |
| [Multi-chip systems](docs/system.md) | `hardwire system`: splitting a model, RTL simulation, emulating 1T models |
| [Hugging Face models](docs/models.md) | `hardwire convert`: what's supported, what's refused and why |
| [Planning big models](docs/planning.md) | `hardwire plan`: process nodes, wafers, power, assumptions |
| [Mask ROM](docs/mask-rom.md) | how weights become layout, and how it's checked |
| [Full-chip layout](docs/layout.md) | `hardwire layout`: pads, host port, link, SRAM/ROM macros, place and route, DRC/LVS |
| [The board](docs/board.md) | `hardwire board` / `run-board`: schematic, routed PCB, fab files, firmware |
| [From package to silicon](docs/tapeout.md) | shuttles, costs, what to do before tape-out |
| [Small networks](docs/small-networks.md) | `hardwire net`: small classifiers to a Tiny Tapeout tile |

Measured numbers behind the claims live in [`results/`](results/).

## Running the tests

```bash
python tests/test_llm_chip.py stories260K.bin tok512.bin   # dense chips, many engine sizes, bit-exact
python tests/test_moe_chip.py stories260K.bin tok512.bin   # mixture of experts
python tests/test_mla_chip.py tok512.bin                   # latent attention, Kimi/DeepSeek routing
python tests/test_window.py stories260K.bin tok512.bin     # sliding-window attention
python tests/test_system.py stories260K.bin tok512.bin     # multi-chip systems in RTL
python tests/test_hf.py tok512.bin                         # Hugging Face import vs transformers
python tests/test_multichip.py                             # the planner
python tests/test_rom.py                                   # ROM banks and layouts
python tests/test_chiptop.py tok512.bin                    # the die through its pads: SPI, link, SRAM
python tests/test_board.py stories260K.bin tok512.bin      # board circuit, KiCad files, firmware
```

## Acknowledgements

Built on the shoulders of the [IHP Open PDK](https://github.com/IHP-GmbH/IHP-Open-PDK),
[OpenROAD](https://theopenroadproject.org), [Yosys](https://github.com/YosysHQ/yosys),
[Verilator](https://www.veripool.org/verilator/), [KLayout](https://www.klayout.de),
[Tiny Tapeout](https://tinytapeout.com) and Karpathy's
[llama2.c](https://github.com/karpathy/llama2.c) models.

## License

Free for personal use, research, education and other noncommercial purposes under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Using it in or for a company, or selling chips
made with it, needs written permission: open an issue to get in touch. Third-party files in
`pdk/ihp-sg13g2/` (IHP Open PDK, Apache 2.0; OpenROAD-flow-scripts, BSD 3-Clause) and
`templates/ttihp-verilog-template/` (Tiny Tapeout, Apache 2.0) keep their own licenses; see
`pdk/ihp-sg13g2/NOTICE.md`.
