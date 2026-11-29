"""End-to-end: Llama models on the simulated LLM chip must match the golden model bit-exactly,
for several engine configurations (weight-ROM banks, attention heads in parallel, words per cycle).

usage: python tests/test_llm_chip.py stories260K.bin tok512.bin [steps]
"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.llm.run_chip import build, golden_run, simulate
from hardwire.llm.model import FloatLlama, LlamaConfig, generate
from hardwire.llm.planner import cycles_per_token
from hardwire.llm.qat import write_llama2c


def random_model(path):
    """A differently shaped Llama: head size 16, 4 heads, 2 KV heads, 2 layers."""
    c = LlamaConfig(dim=64, hidden_dim=96, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=512, seq_len=64)
    rng = np.random.default_rng(3)
    P = {"tok_emb": rng.normal(0, 1, (512, 64)), "rms_att": rng.uniform(0.5, 1.5, (2, 64)),
         "rms_ffn": rng.uniform(0.5, 1.5, (2, 64)), "rms_final": rng.uniform(0.5, 1.5, 64)}
    for k, sh in [("wq", (2, 64, 64)), ("wk", (2, 32, 64)), ("wv", (2, 32, 64)), ("wo", (2, 64, 64)),
                  ("w1", (2, 96, 64)), ("w2", (2, 64, 96)), ("w3", (2, 96, 64))]:
        P[k] = rng.normal(0, 1 / np.sqrt(sh[-1]), sh)
    write_llama2c(path, c, P)


def check(model, tok, steps, nb, ap, wpc, prompt_text=""):
    with tempfile.TemporaryDirectory() as d:
        W, T, q, im = build(model, tok, d, nb=nb, ap=ap, wpc=wpc)
        prompt = T.encode(prompt_text) if prompt_text else [1]
        gold = golden_run(q, prompt, steps)
        chip, _ = simulate(d, im, prompt, steps)
        assert [g for g in gold] == [c[:3] for c in chip], (nb, ap, wpc, gold[:3], chip[:3])
        assert all(c[3] == cycles_per_token(W.cfg, nb, ap, c[0], wpc=wpc) for c in chip), "cycle model"
        print(f"banks={nb} heads={ap} wpc={wpc}: {len(chip)} tokens bit-exact, "
              f"{np.mean([c[3] for c in chip]):.0f} cycles/token (cycle model exact)")
        return W, T


def main(model, tok, steps=24):
    W, T = check(model, tok, steps, 1, 1, 1)
    assert T.decode(generate(FloatLlama(W), [1], 12)).startswith("Once upon a time, there was")
    check(model, tok, steps, 8, 8, 1, "Zoo")
    check(model, tok, steps, 64, 8, 1)
    with tempfile.TemporaryDirectory() as d:
        rm = os.path.join(d, "random_hs16.bin")
        random_model(rm)
        long_prompt = "Once upon a time there was a big red ball in the park and a little dog who liked to run"
        check(rm, tok, steps, 4, 2, 2, long_prompt)
        check(rm, tok, steps, 1, 1, 1, long_prompt)
    print("OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
