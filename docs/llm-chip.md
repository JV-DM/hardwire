# Building an LLM chip: `hardwire chip`

```bash
hardwire chip MODEL.bin TOKENIZER.bin -o OUT [options]
```

One command takes a llama2.c model to a verified chip package:

| step | what happens | output |
|---|---|---|
| plan | picks the engine size (or uses yours) and checks the chip fits one die | `reports/build.json` |
| compile | weights → integer model → program + ROM images → Verilog | `rtl/` |
| verify | simulates the chip RTL on the generated mask-ROM banks and compares every token and logit with the integer model | `reports/build.json` |
| ROMs | layout of every ROM segment, with abstract, timing and LVS views | `rom/` |
| signoff | IHP DRC on every ROM macro, LVS on one macro of each kind | `reports/*.lyrdb`, `*.lvsdb` |
| package | README for the chip, `MANIFEST.json` (sha256 of every file), `TAPEOUT_CHECKLIST.md` | `OUT/` |

If verification finds a single mismatch, the build stops and says so.

## Options

| option | meaning |
|---|---|
| `--wbits 8\|4\|2` | weight precision. 4 and 2 (ternary) need a model trained for it; see `hardwire.llm.qat` |
| `--context N` | KV-cache length. A shorter context makes the chip much smaller |
| `--banks --heads --wpc --ppc --rows` | set the engine size by hand ([concepts.md](concepts.md) explains each) |
| `--objective efficient\|smallest\|fastest` | automatic size: most tokens/s per mm² (default), smallest area, or highest speed |
| `--target-tps N` | smallest chip that reaches N tokens/s |
| `--max-area A` | fastest chip within A mm² |
| `--clock-mhz` | clock used for the speed numbers (default 50) |
| `--steps N` | tokens to verify (default 32) |
| `--prompt TEXT` | prompt for the verification run |
| `--no-gds`, `--no-signoff` | skip ROM layout / DRC+LVS (faster) |
| `--synth` | also synthesize the engine core with Yosys for its real cell area |

Without size options, hardwire picks the engine size that gives the most tokens per second
per mm² of silicon. For stories260K with int4 weights and a 128-token context, that is 32
banks × 32 lanes and 8 heads: about 47,000 tokens/s in about 21 mm² (planner estimate).

## Example

```bash
hardwire chip stories260K.bin tok512.bin -o chip260k --wbits 4 --context 128 --banks 8 --heads 8 --ppc 4
```

The package then contains, among other things:

```text
chip260k/
  README.md               what the chip is, its speed and area, what was verified
  TAPEOUT_CHECKLIST.md    done / open before a foundry submission
  MANIFEST.json           sha256 of every file
  rtl/llm_engine.v        the chip (top module llm_chip), plus ROM images (*.hex)
  rtl/rom/*.v             every ROM bank: array models + periphery
  rtl/rerun_verification.sh
  rom/*.gds *.lef *.lib *.cir   layout and views of every ROM segment
  reports/build.json      every number of the build
```

## Watching the chip generate text

```bash
hardwire run stories260K.bin tok512.bin --prompt "Once upon a time" --steps 200 [--mask-rom]
```

`hardwire run` compiles the model, simulates the chip and prints the generated text next to
the floating-point model's text. It accepts the same engine-size options.
`--mask-rom` runs on the generated ROM banks instead of behavioural memories (slower).

## Models

The engine supports the Llama architecture: RMSNorm, rotary embeddings, grouped-query
attention, SwiGLU, and an embedding shared with the classifier. Mixture-of-experts and
latent attention are planned (the multi-chip planner already estimates them).
