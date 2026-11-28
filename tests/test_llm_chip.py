"""End-to-end: stories260K on the simulated LLM chip must match the golden model bit-exactly.

usage: python tests/test_llm_chip.py stories260K.bin tok512.bin [steps]
"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.llm.run_chip import build, golden_run, simulate
from hardwire.llm.model import FloatLlama, generate


def main(model, tok, steps=24):
    with tempfile.TemporaryDirectory() as d:
        W, T, q, im = build(model, tok, d)
        # the float reference must reproduce llama2.c's published sample
        assert T.decode(generate(FloatLlama(W), [1], 12)).startswith("Once upon a time, there was")
        for prompt in ([1], T.encode("Zoo")):
            gold = golden_run(q, prompt, steps)
            chip, _ = simulate(d, im, prompt, steps)
            assert [g for g in gold] == [c[:3] for c in chip], (prompt, gold[:3], chip[:3])
            gen = [c[1] for c in chip][len(prompt) - 1:]
            print(repr(T.decode(prompt[1:] + gen)), "bit-exact")
    print("OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
