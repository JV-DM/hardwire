# hardwire

**Turn a trained language model into a chip that runs only that model.**

GPUs spend most of their time and energy moving weights from memory to the compute units, once
for every token they generate. hardwire skips that entirely: it bakes the weights into the
silicon as mask ROM, sitting right next to a small engine generated for that one model. The
chip can't run anything else, but it never has to fetch a weight again.

You hand it a model; it hands you back a plan, Verilog, ROM layouts and a simulation that
matches the reference model bit for bit. It goes from a 260K-parameter toy that fits on a cheap
130 nm shuttle chip all the way to a plan for Kimi K2, a 1-trillion-parameter model, spread over
32 chips or a single wafer.

<p align="center">
  <img src="docs/img/kimi-k2-wafer-plan.png" width="420" alt="Kimi K2 planned on one 300 mm wafer: 36 regions chained together">
  <img src="docs/img/rom-bits-closeup.png" width="420" alt="Close-up of generated mask-ROM layout on IHP 130 nm">
</p>
<p align="center"><sub>Left: Kimi K2 (1T parameters) planned on one 3 nm wafer, a token travels region 0 → 35.
Right: real generated weight ROM on IHP 130 nm, every via is one bit of the model.</sub></p>

> **Status:** a working research compiler, not a product. Everything below 130 nm is an
> estimate, nothing has been fabricated yet, and the board-level pieces are still missing
> (see [What's missing](#whats-missing)). Same idea as [Taalas](https://taalas.com)'
> hardwired Llama chip, but out in the open.

## What it can do

- **Plan any model.** Llama, Mistral, Mixtral, DeepSeek-V3, Kimi K2 or any Hugging Face
  `config.json`: how many chips, how big, how fast, how much power, on 130 nm down to 3 nm,
  on boards or on one wafer.
- **Build a chip.** Generates the engine RTL and the weight ROM for models that fit one chip,
  signs off the ROM layouts with IHP's own DRC/LVS decks, and simulates the chip writing text.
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

The model-to-chip part works. What stands between this and a box you can plug into a computer:

- [ ] **Full-chip layout.** The ROM blocks are signed off one by one; placing and routing them
      together with the engine logic, adding the pad ring and running full-chip DRC/LVS is next.
- [ ] **KV cache as real SRAM macros.** The cache is behavioural RTL today; it needs a foundry
      SRAM compiler.
- [ ] **Chip-to-chip links.** Chips pass the residual over a wide parallel port in the RTL;
      real chips need serial links (SerDes / UCIe IP) and a small link protocol.
- [ ] **Host interface.** A simple serial port on the first and last chip, plus a PC program
      that sends tokens in and reads tokens out.
- [ ] **The board.** Packages for the chips, a PCB that chains them, voltage regulators (about
      0.75 V core, 5–10 W per chip), clock distribution, a management microcontroller for
      power-up and temperature, and a host bridge (FPGA or PCIe controller) to the computer.
- [ ] **Enclosure and cooling.** Heatsinks and fans for a 160–400 W system, or a cold plate
      and vertical power delivery for the wafer version.
- [ ] **Driver and API.** A small server on the PC that tokenizes text and speaks an
      OpenAI / llama.cpp style API.
- [ ] **Real silicon.** A first demo chip on an IHP 130 nm shuttle (about €30–85k, or free
      through IHP's open-source runs) would prove the ROM and engine in hardware.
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
| [From package to silicon](docs/tapeout.md) | the remaining tape-out steps, shuttles, costs |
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
