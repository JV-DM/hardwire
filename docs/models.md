# Using models from Hugging Face

hardwire can take a checkpoint straight from Hugging Face, convert it to its own `.npz` format and
build a chip from it. The steps are: check the size, download, convert, then plan, build or run.

## 1. Check the size first

A chip stores every weight in its wiring, so size decides everything. Before downloading gigabytes,
fetch only the `config.json` and ask `hardwire plan` what it would take:

```
huggingface-cli download HuggingFaceTB/SmolLM2-135M config.json --local-dir smollm2
hardwire plan smollm2/config.json --node n5 --wbits 4
```

As a rough guide, one 130 nm die (IHP) holds models of a few hundred thousand weights, such as
`stories260K`. Even a "small" Hugging Face model like SmolLM2-135M or TinyLlama-1.1B needs an
advanced node, several chips or both; `hardwire plan` tells you how many and how large
(see [planning.md](planning.md)).

## 2. Download

```
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir tinyllama
```

The folder needs `config.json`, the weights as `*.safetensors` (one file, or several with
`model.safetensors.index.json`) and, for text in and out, `tokenizer.json`. Gated models
(Llama, some Mistral ones) need `huggingface-cli login` and accepting the licence on the website first.

## 3. Convert

```
hardwire convert tinyllama tinyllama.npz --tokenizer tinyllama_tok.bin --context 2048
```

| argument | meaning |
|---|---|
| `MODEL_DIR` | the downloaded folder |
| `OUT` | the hardwire model file to write (`.npz`) |
| `--tokenizer FILE` | also convert `tokenizer.json` to the llama2.c tokenizer format used by `hardwire chip` and `hardwire run`; a small `FILE`-without-extension`.json` next to it records the special token ids |
| `--context N` | tokens the chip keeps in its KV cache (default 2048, capped at the model's maximum) |

The converter reads the weights with numpy only (no PyTorch needed), in float32, float16 or bfloat16,
and prints a summary of the model it wrote plus any notes about it.

What it does on the way:

- renames the Hugging Face tensors to hardwire's (`q_proj` → `wq`, `gate_proj` → `w1`, …);
- reorders the rows of the query and key projections, because Hugging Face rotates pairs of
  dimensions `(j, j + head_dim/2)` while hardwire, like llama2.c, rotates neighbours `(2j, 2j+1)`;
  the model computes exactly the same thing;
- turns the Llama 3 rotary scaling (`rope_scaling` with `rope_type: llama3`) into an explicit table
  of rotation frequencies stored in the model;
- keeps the latent-attention weights of DeepSeek-V2/V3 models as they are (`q_a_proj`, `q_b_proj`,
  `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj` and the two latent norms); only the rotary rows are
  reordered when the checkpoint does not already rotate neighbours (`rope_interleave: false`);
- stacks the experts of a Mixtral model and keeps its router; Mixtral's routing (softmax over all
  experts, keep the top k, renormalise) is the same as hardwire's softmax over the top k.

Measured on small random models built with `transformers` (`tests/test_hf.py`), the converted
models reproduce the `transformers` logits to about 1e-6 of their size (float32 checkpoints) or
3e-4 (bfloat16), and then run bit-exact on the simulated chip.

## 4. Plan, build, run

```
hardwire plan tinyllama/config.json --node n5
hardwire chip tinyllama.npz tinyllama_tok.bin -o chip_tinyllama --context 2048
hardwire run  tinyllama.npz tinyllama_tok.bin --prompt "Once upon a time" --steps 100
```

`chip` and `run` work the same as for llama2.c models ([llm-chip.md](llm-chip.md)). `run`
simulates the whole chip in software, which is slow for anything beyond a few million weights.

## What is supported

| family | `architectures` in config.json | notes |
|---|---|---|
| Llama 1/2/3 | `LlamaForCausalLM` | Llama 3 rotary scaling included |
| Mistral | `MistralForCausalLM` | sliding-window attention must be at least `--context` |
| Mixtral | `MixtralForCausalLM` | mixture of experts |
| TinyLlama, SmolLM, OpenLLaMA, … | `LlamaForCausalLM` | anything that is a plain Llama |
| DeepSeek-V2/V3 shapes with dense layers only | `DeepseekV3ForCausalLM`, `DeepseekV2ForCausalLM` | multi-head latent attention, with or without query compression; plain rotary only |

## What is refused, and why

The converter stops with a message instead of producing a chip that computes something else.

| model | reason |
|---|---|
| DeepSeek-V2/V3, Kimi K2 with routed experts | their latent attention is supported, but their expert layers are not yet: V3 and K2 score experts with a sigmoid plus a selection bias, pick them group by group and scale the result; V2 does not renormalise its gates; and the first layers are dense while the rest are experts. The chip's router computes a softmax over the top-k logits in every layer. `hardwire plan` sizes these models (Kimi K2 included) |
| Qwen2, Qwen2.5 | biases on the query/key/value projections, which the engine has no wiring for |
| Qwen2-MoE | the same biases, plus a gated shared expert |
| Qwen3 | an extra normalisation on queries and keys |
| Gemma, Gemma 2 | GeGLU activation and a different RMSNorm; Gemma 2 adds logit soft-capping and alternating sliding-window layers |
| Phi | LayerNorm, biases and rotary on only part of each head |
| any model with `attention_bias` or `mlp_bias` | biases are not supported |
| activation other than SiLU | the chip's feed-forward block is SwiGLU |
| other rotary scalings (`linear`, `dynamic`, `yarn`, …) | only plain and Llama 3 rotary are supported (latent attention: plain only) |
| Mistral with `sliding_window` below `--context` | the chip attends to the whole context; lower `--context` or use a model without the window |
| PyTorch `.bin` checkpoints | only safetensors is read; most models on the Hub ship both |

## Limits to know about

- **Separate output table.** Models whose output (classifier) matrix differs from their input
  embedding (`tie_word_embeddings: false`, as in Llama 3.1-8B, Mistral 7B, Mixtral and TinyLlama)
  get two int8 tables in the chip's ROM; tied models store one.
- **Start and end tokens.** `hardwire chip` and `hardwire run` read the start-of-text and
  end-of-text ids from the tokenizer side file (Llama 3: 128000, SmolLM2: 0); llama2.c tokenizers
  without a side file use 1 for both, as `run.c` does.
- **Prompt encoding.** For SentencePiece-style vocabularies (Llama 2, TinyLlama, Mistral) text is
  decoded exactly and plain ASCII prompts are encoded as Hugging Face does; a whole character in the
  vocabulary (accented letter, emoji) is used before falling back to bytes, as `run.c` does.
  For byte-level vocabularies (Llama 3, SmolLM, GPT-2 style) decoding is exact but prompt encoding
  is approximate: the model still reads valid text, just split into different tokens.
- **Memory.** Conversion holds the whole model in float32: about 4 bytes per weight, so 4.4 GB of
  RAM for TinyLlama-1.1B and about 32 GB for an 8B model.
- **Normalisation epsilon.** hardwire's float reference uses 1e-5 inside RMSNorm; models trained
  with 1e-6 differ by a negligible amount, and the converter notes it.
