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
| OpenROAD | place and route: small networks, full LLM dies (`hardwire layout`) | OSS CAD Suite / litex-hub conda |
| OpenROAD-flow-scripts (just its `flow/platforms/ihp-sg13g2`) | I/O cells, SRAM macros, bond pads, fill rules for `hardwire layout` | `git clone https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts` |
| [pycell4klayout-api](https://github.com/IHP-GmbH/pycell4klayout-api) + IHP PDK | the IHP seal ring PCell in `hardwire layout` | `git clone`, then `IHP_PYCELL_API=.../source/python`; the PDK's `pypreprocessor` submodule must be checked out |
| KiCad 7 (`kicad-cli` and the `pcbnew` Python module) | `hardwire board` | `apt install kicad` (the module lives in the system Python: set `KICAD_PYTHON` if it is not `/usr/bin/python3`) |
| Freerouting + Java 21 | autorouting in `hardwire board` | download the jar from github.com/freerouting/freerouting and set `FREEROUTING_JAR`; 1.9 needs `xvfb-run` on a server |
| VACASK (`pip install vacask`) | re-running the ROM transistor-level characterization | optional: the results ship in `results/` |

Tell hardwire where the PDK and tools are with environment variables:

```bash
export IHP_PDK=$HOME/IHP-Open-PDK/ihp-sg13g2     # signoff and characterization
export YOSYS=/path/to/yosys                        # only if not on PATH
export OPENROAD=/path/to/openroad                  # only if not on PATH
export HARDWIRE_ORFS_PLATFORM=$HOME/OpenROAD-flow-scripts/flow/platforms/ihp-sg13g2   # hardwire layout
export IHP_PYCELL_API=$HOME/pycell4klayout-api/source/python                          # seal ring
export FREEROUTING_JAR=$HOME/freerouting-1.9.0.jar                                    # hardwire board
```

A full LLM die is big for open tools: synthesis takes about an hour and routing several hours
on a laptop, and detailed routing wants about 4–6 GB of memory.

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
