#!/bin/sh
# Compile Karpathy's stories260K (llama2.c format) into the LLM chip and generate text on the simulated RTL.
# Get the model: https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K (stories260K.bin, tok512.bin)
# sha256(stories260K.bin) = b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696
set -e
python3 -m hardwire.llm.run_chip stories260K.bin tok512.bin -o build_llm --steps 200
python3 -m hardwire.llm.run_chip stories260K.bin tok512.bin -o build_llm_zoo --prompt "Zoo" --steps 150
