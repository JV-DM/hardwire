# Getting started

## 1. Install hardwire

```bash
git clone https://github.com/JV-DM/hardwire && cd hardwire
pip install -e .
hardwire --help
```

`hardwire plan` works now: it needs only Python and numpy.

## 2. Install the chip tools you need

Each step of a chip build uses one open-source tool. You only need the tools for the steps
you run.

| tool | needed for | install |
|---|---|---|
| Verilator ≥ 5 | simulating the LLM chip (`hardwire chip`, `hardwire run`) | `apt install verilator` |
| Icarus Verilog | ROM tests, small-network flow | `apt install iverilog` |
| `klayout` Python module | writing ROM layouts (GDS), reading DRC reports | `pip install klayout` |
| KLayout ≥ 0.30.5 with Ruby | DRC and LVS signoff with IHP's rule decks | klayout.de packages; or build it (below) |
| IHP Open PDK | signoff decks, transistor models | `git clone https://github.com/IHP-GmbH/IHP-Open-PDK` |
| Yosys | `--synth` (engine area), small-network flow | `apt install yosys` or OSS CAD Suite |
| OpenROAD | small-network place and route | OSS CAD Suite / litex-hub conda |
| VACASK (`pip install vacask`) | re-running the ROM transistor-level characterization | optional: the results ship in `results/` |

Tell hardwire where the PDK and tools are with environment variables:

```bash
export IHP_PDK=$HOME/IHP-Open-PDK/ihp-sg13g2     # signoff and characterization
export YOSYS=/path/to/yosys                        # only if not on PATH
export OPENROAD=/path/to/openroad                  # only if not on PATH
```

### KLayout without a GUI (servers)

IHP's rule decks need KLayout 0.30.5 or newer, with Ruby. If your distribution has an
older KLayout, build a command-line-only version:

```bash
git clone --depth 1 --branch v0.30.5 https://github.com/KLayout/klayout
sudo apt install qtbase5-dev ruby-dev python3-dev zlib1g-dev
cd klayout && ./build.sh -without-qt -ruby /usr/bin/ruby -python /usr/bin/python3 -j4 -prefix $HOME/klayout-0.30
export KLAYOUT_DIR=$HOME/klayout-0.30 KLAYOUT_SRC=$PWD
```

`tools/rom_signoff.sh` then runs the decks through KLayout's `strmrun`.

## 3. Get a model

The LLM flow reads models in the llama2.c format. The tiny story-telling models by
Andrej Karpathy are a good start:

```bash
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

To plan bigger models you don't need any weights. Use a preset (`hardwire plan --help`
lists them) or the `config.json` of any Hugging Face model.

## 4. First chip

```bash
hardwire chip stories260K.bin tok512.bin -o my_chip --wbits 4 --context 128
```

This takes a few minutes, most of it compiling the simulator. Then open `my_chip/README.md`.
[llm-chip.md](llm-chip.md) explains every option and output.
