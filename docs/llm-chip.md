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
attention, SwiGLU, and an embedding that is shared with the classifier or stored as its own
table. It also supports
**mixture-of-experts** feed-forward layers in the Mixtral / DeepSeek style:

- a router picks the top-k experts per token (ties go to the lowest index);
- their gates are a softmax over the k chosen logits, computed with the exp2 table and one exact division;
- each chosen expert's output is added to the residual scaled by its gate;
- optional shared experts are always on.

It also supports **multi-head latent attention** (MLA, from DeepSeek-V2/V3 and Kimi K2), see
below.

Models come as llama2.c `.bin` files or as hardwire `.npz` files. To make a mixture-of-experts
model from a dense one ("upcycling": every expert starts as a copy of the feed-forward block):

```bash
python -m hardwire.llm.model upcycle stories260K.bin stories260K_moe8.npz --experts 8 --top-k 2
hardwire chip stories260K_moe8.npz tok512.bin -o chip_moe --context 128
```

The upcycled stories260K has 1.4M parameters and writes the same stories as the original. On the
chip, every token and logit matches the integer model (`tests/test_moe_chip.py`, which also
covers random models with shared experts, 5 or 7 experts, top-1 and top-3 routing, and ternary
weights).

### How routing runs on the chip

| step | instruction | cycles |
|---|---|---|
| router logits | `ROUTE`: a matrix–vector product over the E experts | as any matrix of E rows |
| pick the top k | k scans over the E logits, 8 × rows logits compared per cycle | k × ⌈E / (8 × rows)⌉ |
| gates | one exp2 table lookup per chosen expert, then one 32-step division | k + 32 |
| experts | `MATVEC` with indirect addressing: expert `sel[j]` sits at `base + sel[j] × stride` in the ROM | as a dense FFN, k times |
| combine | the last expert matrix adds its output × gate to the residual | — |

All experts are in the weight ROM; only the chosen ones are read for a token.

### Sliding-window attention (Mistral, Ministral, Gemma-style local / global layers)

Each attention layer can have its own window W: it attends to the last W positions only. On the
chip, that layer's KV cache is a ring of W positions (position p is stored in slot p mod W), so its
memory and its attention time stop growing once W tokens have been seen; full-attention layers keep
the whole context. Because the attention unit sums scores and values exactly, scanning the ring in
slot order gives the same result as scanning in time order. `tests/test_window.py` runs windowed
and mixed local / global models, latent attention with windows, the mask ROM and a 3-die system,
for 40 tokens so every ring wraps several times: bit-exact, with exact cycle models.
`tests/test_hf.py` checks Mistral, Ministral and Mixtral checkpoints with an 8-token window against
`transformers` on a 16-token sequence.

### Multi-head latent attention (DeepSeek-V3, Kimi K2)

MLA caches one small latent vector per token instead of a key and a value per head: for
Kimi K2, 512 + 64 values per token and layer instead of 2 × 64 heads × 128. The chip runs it
in the "absorbed" form used for decoding, so the latent is never expanded back into per-head
keys and values:

| step | instruction | notes |
|---|---|---|
| query latent | `MATVEC` W_qa, then `NORM` of that activation vector | the norm reads an activation instead of the residual (mode `ASRC`, 1/n and ε in the instruction) |
| per-head queries | `MATVEC` W_q,nope; one `MATVEC` W_q,rope for all heads with a strided output (head h's rows land next to its latent query); per head `MATVEC` W_uk,hᵀ | W_uk,hᵀ turns head h's query into the latent's coordinates, so it can be scored against the cache directly |
| key latent | `MATVEC` W_dkv, `NORM` of the first kv_lora values in place, `ROPE` on the last rope_dim | the cache entry is [c_kv, k_pe] |
| attention | `KVSTORE`, `ATTN` with one key head shared by all heads | values are read from the key cache (no value cache); scores = q_c·c_kv + q_pe·k_pe |
| output | per head `MATVEC` W_uv,h on the c_kv part of its output, then `MATVEC` W_o adding to the residual | |

The two score terms are quantized to the same scale (per-row scales of the query matrices are
chosen so that s(q_c)·s(c_kv) = s(q_pe)·s(k_pe)). `tests/test_mla_chip.py` runs random MLA models,
with and without query compression, with mixture-of-experts layers, ternary weights and the
mask ROM: every token and logit matches the integer model and the cycle model is exact.

Per-head matrices with few rows (W_uv,h has v_dim rows) keep only that many banks busy; on dies
with many banks this costs a little speed, and the planner counts it exactly. The attention unit
loads queries and writes outputs 8 × rows values per cycle, which matters for MLA's wide heads
(576 values each).

Hugging Face DeepSeek-V3 and Kimi K2 checkpoints convert directly (see [models.md](models.md)).

### DeepSeek-V3 / Kimi K2 routing

The router has a second mode for these models: each expert's score is the sigmoid of its logit
(looked up in a table, Q15) plus a learned selection bias; with expert groups (DeepSeek-V3: 8
groups, the best 4 compete) the sum of each group's two best scores decides which groups take
part; the k best scores win; the gates are the chosen sigmoids divided by their sum. The routed
scaling factor (2.5 for DeepSeek-V3, 2.827 for Kimi K2) is folded into the experts' output scales.
Leading dense layers (`first_k_dense_replace`) and an expert width different from the dense FFN
width are supported. `tests/test_mla_chip.py` and `tests/test_hf.py` check all of this bit for
bit against the integer model, including Kimi-K2- and DeepSeek-V3-shaped models converted from
`transformers`, YaRN rotary and fp8 checkpoints.
