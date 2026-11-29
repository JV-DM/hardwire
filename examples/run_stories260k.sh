#!/bin/sh
# From Karpathy's stories260K (llama2.c format) to a verified chip package.
# Model: https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K (stories260K.bin, tok512.bin)
# sha256(stories260K.bin) = b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696
set -e
hardwire run stories260K.bin tok512.bin --prompt "Once upon a time" --steps 100      # text from the simulated chip
hardwire chip stories260K.bin tok512.bin -o chip_stories260k --wbits 4 --context 128  # complete chip package
hardwire plan stories260K --node ihp130 --wbits 4 --context 128                        # the plan behind it
