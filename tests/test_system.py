"""Multi-die systems: a model split over several dies (expert layers split by expert ranges, the
classifier split by rows) must produce the integer model's tokens and logits bit for bit, every
die's cycle count must equal the instruction-level cycle model, and the emulator (integer model +
cycle model, used for systems too big for RTL) must agree with the RTL system.

    python tests/test_system.py stories260K.bin tok512.bin
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mla_models import random_mla                                                     # noqa: E402
from hardwire.llm import system as S                                                  # noqa: E402
from hardwire.llm.compiler import compile_llm                                         # noqa: E402
from hardwire.llm.intmodel import IntLlama, Params                                    # noqa: E402
from hardwire.llm.model import Tokenizer, load_model                                  # noqa: E402


def run(model, tok, die_items, label, steps=10, cfg=None, wbits=8):
    W = load_model(model)
    T = Tokenizer(tok, W.cfg.vocab_size)
    q = IntLlama(W, [[1], T.encode("Tom and"), T.encode("The dog")], Params(WB=wbits))
    if isinstance(die_items, int):
        die_items = S.split_evenly(q, die_items)
    out = tempfile.mkdtemp(prefix="sys_")
    cfgs = cfg or [dict(nb=4, ap=2, rr=1)] * len(die_items)
    ims = S.build_system(q, die_items, out, cfgs)
    r = S.verify(q, ims, out, [1], steps)
    em = S.emulate(q, [compile_llm(q, items=it, dry=True, **c) for it, c in zip(die_items, cfgs)], [1], steps,
                   log=lambda *_: None)
    shutil.rmtree(out, ignore_errors=True)
    same = em["generated"] == r["generated"] and \
        all(abs(a - b) < 1e-9 for a, b in zip(em["cycles_per_die"], r["cycles_per_die"]))
    good = r["mismatches"] == 0 and r["cycle_model_exact"] and same
    print(f"{label}: {len(die_items)} dies [{' | '.join(S.describe(i) for i in die_items)}]: {r['tokens']} tokens "
          f"{'bit-exact' if r['mismatches'] == 0 else str(r['mismatches']) + ' MISMATCHES'}, cycle model "
          f"{'exact' if r['cycle_model_exact'] else 'WRONG'}, emulator {'agrees' if same else 'DIFFERS'}", flush=True)
    return good


def main(model, tok):
    d = tempfile.mkdtemp(prefix="sys_models_")
    kimi = random_mla(os.path.join(d, "kimi.npz"), layers=3, E=8, k=2, shared=1, hid=64, moe_hid=32, first_dense=1,
                      router="sigmoid", route_scale=2.5, bias=0.05, seed=5)
    dsv3 = random_mla(os.path.join(d, "dsv3.npz"), layers=3, E=16, k=3, shared=1, hid=64, moe_hid=16, first_dense=1,
                      router="sigmoid", route_scale=2.5, bias=0.05, n_group=4, topk_group=2, seed=6)
    V = 512
    ok = [run(model, tok, 3, "stories260K"),
          run(model, tok, [[("embed",), ("attn", 0), ("ffn", 0, 0, None, True), ("attn", 1), ("ffn", 1, 0, None, True),
                            ("attn", 2), ("ffn", 2, 0, None, True), ("attn", 3), ("ffn", 3, 0, None, True),
                            ("attn", 4), ("ffn", 4, 0, None, True), ("head", 0, 200, True)],
                           [("head", 200, 352, False)], [("head", 352, V, False)]],
              "stories260K, classifier over 3 dies"),
          run(kimi, tok, 4, "Kimi-K2-like"),
          run(kimi, tok, [[("embed",), ("attn", 0), ("ffn", 0, 0, None, True), ("attn", 1), ("ffn", 1, 0, 3, True)],
                          [("ffn", 1, 3, 4, False)], [("ffn", 1, 4, 8, False), ("attn", 2), ("ffn", 2, 0, 1, True)],
                          [("ffn", 2, 1, 8, False), ("head", 0, 300, True)], [("head", 300, V, False)]],
              "Kimi-K2-like, uneven expert splits", cfg=[dict(nb=4, ap=2, rr=1), dict(nb=2, ap=1, rr=2),
                                                        dict(nb=8, ap=4, rr=1), dict(nb=4, ap=2, rr=2),
                                                        dict(nb=1, ap=1, rr=1)]),
          run(dsv3, tok, 5, "DeepSeek-V3-like (groups)"),
          run(kimi, tok, [[("embed", 0, 200)], [("embed", 200, 512), ("attn", 0), ("ffn", 0, 0, None, True)],
                          [("attn", 1), ("ffn", 1, 0, None, True), ("attn", 2), ("ffn", 2, 0, 5, True)],
                          [("ffn", 2, 5, 8, False), ("head", 0, V, True)]],
              "Kimi-K2-like, embedding over 2 dies"),
          run(kimi, tok, 3, "Kimi-K2-like ternary", wbits=2)]
    shutil.rmtree(d, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
