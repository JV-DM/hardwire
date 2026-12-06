# hardwire

**A compiler that turns a trained AI model into a chip that runs only that model.**

Normal AI chips (GPUs) load the model's weights from memory for every word they produce,
and moving that data costs most of the time and energy. hardwire instead builds the weights
*into the silicon* as a mask-programmed ROM next to a fixed compute engine. You get a chip
that can't run anything else, but runs its one model very fast and very efficiently. The
company Taalas showed this with an 8-billion-parameter chip in 2026; hardwire is an open
compiler for the same idea.

You give it the model's weights. It gives you:

- a **plan**: how many chips, how big, how fast, for any model from 260K to 1T+ parameters
- for models that fit one chip, a **chip package** in the open IHP 130 nm process: Verilog,
  ROM layouts (GDS), timing and LVS views, and reports. The simulated chip reproduces the
  reference model bit for bit.

```text
weights ──► plan ──► compile ──► verify ──► ROM layouts ──► signoff ──► chip package
            (how many   (Verilog)  (bit-exact   (GDS, LEF,      (IHP DRC
             chips)                 simulation)  Liberty)        and LVS)
```

## What works today

| | status |
|---|---|
| Plan any Llama / Mistral / Qwen / Mixtral / DeepSeek-V3 / Kimi K2 model on 1–100+ chips, or on one wafer | ✅ `hardwire plan` (`--wafer`) |
| Llama-style LLM → chip RTL that generates text, bit-exact with the reference model | ✅ `hardwire chip` |
| Weights as mask-ROM layout (IHP 130 nm), DRC-clean and LVS-matched with IHP's own rule decks | ✅ |
| ROM read timing from transistor-level simulation (IHP models, slow/typical/fast corners) | ✅ |
| Small classifier networks → fully routed chip + Tiny Tapeout project | ✅ `hardwire net` |
| KV cache as SRAM macros, full-chip place & route, pad ring, foundry submission | ⬜ open (each package's `TAPEOUT_CHECKLIST.md`) |
| Mixture-of-experts models (router, top-k, gated experts, shared experts) on the chip, bit-exact | ✅ |
| Latent attention (DeepSeek-V3 / Kimi K2 style) in the generated engine | ⬜ planned (the planner estimates it) |

## Install

```bash
git clone https://github.com/JV-DM/hardwire && cd hardwire
pip install -e .                      # Python 3.9+, numpy
```

That is enough for `hardwire plan`. Building chips also needs open-source EDA tools
(Verilator, Yosys, KLayout, the IHP PDK). [docs/getting-started.md](docs/getting-started.md)
lists what each step needs and how to install it.

## Quick start

**1. How many chips would a model need?** (seconds; no weights needed)

```bash
hardwire plan llama-3.1-8b --node n7          # 8B model on 7 nm
hardwire plan kimi-k2 --node n3 --wbits 2      # 1-trillion-parameter model, ternary weights, 3 nm
hardwire plan path/to/config.json --node n5    # any Hugging Face model config
hardwire plan kimi-k2 --node n3 --wbits 2 --wafer   # the whole 1T model on one 300 mm wafer
```

Example result for Kimi K2 (1.03T parameters) on 3 nm with ternary weights: **32 chips**
of up to about 630 mm² each, 19,700 mm² of silicon in total, about 2,300 tokens/s for one
user and up to 63,000 tokens/s across many users. With `--wafer` the same model fits on
**one 300 mm wafer** (36 of its 64 fields), at about 3,500 tokens/s for one user and an
estimated 190–400 W. `hardwire system` turns such a plan into per-die designs and emulates
the whole system bit-exactly ([docs/system.md](docs/system.md)). These figures are estimates; see
[docs/planning.md](docs/planning.md) for what is measured and what is assumed.

**2. Build a chip package for a small LLM** (minutes)

```bash
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
hardwire chip stories260K.bin tok512.bin -o my_chip --wbits 4 --context 128
```

`my_chip/README.md` then describes the chip you built: speed, area, what was verified, and
the text the simulated chip generated. `my_chip/TAPEOUT_CHECKLIST.md` lists what is left
before a foundry submission.

**3. Watch the simulated chip write a story**

```bash
hardwire run stories260K.bin tok512.bin --prompt "Once upon a time" --steps 100
```

**Small classifier networks** (ONNX / weight files) get a fully routed layout and a Tiny
Tapeout project: see [docs/small-networks.md](docs/small-networks.md).

## Documentation

| guide | for |
|---|---|
| [Getting started](docs/getting-started.md) | installing the tools, getting models, first build |
| [How it works](docs/concepts.md) | the ideas in plain language: hardwired weights, the engine, ROM, KV cache, multi-chip |
| [Building an LLM chip](docs/llm-chip.md) | `hardwire chip` and `hardwire run`: options, outputs, verification |
| [Multi-die systems](docs/system.md) | `hardwire system`: a model over several dies, RTL-verified; emulating Kimi K2 (1T) |
| [Hugging Face models](docs/models.md) | `hardwire convert`: Llama, Mistral, Mixtral, DeepSeek latent attention; what is refused and why |
| [Planning big models](docs/planning.md) | `hardwire plan`: multi-chip systems, process nodes, assumptions |
| [Mask ROM](docs/mask-rom.md) | how the weights become layout, and how it is checked |
| [From package to silicon](docs/tapeout.md) | the remaining tape-out steps, shuttles, costs |
| [Small networks](docs/small-networks.md) | `hardwire net`: classifiers to Tiny Tapeout |

Measured results behind the numbers are in [`results/`](results/).

## Tests

```bash
python tests/test_llm_chip.py stories260K.bin tok512.bin   # chip RTL bit-exact, many engine sizes
python tests/test_rom.py                                     # ROM banks read back exactly
python tests/test_multichip.py                               # planner vs published model sizes and exact cycle model
python tests/test_random_models.py 30                        # small-network flow, bit-exact
```

## License

hardwire is free for personal use and other noncommercial purposes (research, study, hobby projects,
education, nonprofits) under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use,
including using it in or for a company or selling chips made with it, needs separate written
permission: open an issue or contact JV-DM. The third-party files in `pdk/ihp-sg13g2/` (IHP Open PDK, Apache 2.0; OpenROAD-flow-scripts,
BSD 3-Clause) and `templates/ttihp-verilog-template/` (Tiny Tapeout, Apache 2.0) keep their own
licenses; see `pdk/ihp-sg13g2/NOTICE.md`.
