"""Hugging Face import checks: tiny random Llama / Mistral / Mixtral models made with transformers
are converted with hardwire.llm.hf and must give the same logits as transformers; the converted
models then run bit-exact on the chip RTL.

    python tests/test_hf.py [tok512.bin]        # needs torch + transformers (skips without them)

tok512.bin (llama2.c stories260K tokenizer) is only used for the chip runs (vocabulary of 512).
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.llm import hf                                      # noqa: E402
from hardwire.llm.model import FloatLlama, load_model, save_model  # noqa: E402

try:
    import torch
    import transformers as T
except ImportError:
    print("SKIP: torch and transformers are needed to build reference models (pip install torch transformers)")
    sys.exit(0)

# DeepSeek-V3 shape with every layer dense (routed-expert layers are refused, see hf.MLA_MOE_REASON)
MLA = dict(q_lora_rank=32, kv_lora_rank=32, qk_rope_head_dim=16, qk_nope_head_dim=16, v_head_dim=16,
           first_k_dense_replace=2, n_routed_experts=8, num_key_value_heads=4, rms_norm_eps=1e-5)
SEQ = [1, 37, 400, 5, 77, 123, 9, 250, 511, 3, 64, 200, 18, 300, 42, 7]
BASE = dict(vocab_size=512, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=128, rms_norm_eps=1e-5)


def make(kind, path, dtype=torch.float32, **kw):
    torch.manual_seed(hash(path) % 1000)
    args = dict(BASE, **kw)
    cfg = {"llama": T.LlamaConfig, "mistral": T.MistralConfig, "mixtral": T.MixtralConfig,
           "deepseek_v3": T.DeepseekV3Config}[kind](**args)
    m = {"llama": T.LlamaForCausalLM, "mistral": T.MistralForCausalLM, "mixtral": T.MixtralForCausalLM,
         "deepseek_v3": T.DeepseekV3ForCausalLM}[kind](cfg)
    with torch.no_grad():                       # larger weights than the default init: sharper logits
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(4.0)
    m = m.to(dtype)
    m.save_pretrained(path)
    return m.float().eval()


def compare(m, W):
    with torch.no_grad():
        ref = m(torch.tensor([SEQ])).logits[0].numpy()
    f = FloatLlama(W)
    ours = np.stack([f.forward(t, p) for p, t in enumerate(SEQ)])
    return float(np.max(np.abs(ours - ref)) / np.max(np.abs(ref)))


CORPUS = ["Once upon a time there was a little girl named Lily.", "She liked to play with her big red ball.",
          "One day Tom and Lily went to the park.", "The dog asked: \"Can I play too?\"", "They were very happy."] * 40
TEXTS = ["Once upon a time", "Lily saw a big red ball.", "The dog asked: \"Can I play?\"", "Tom\nand Lily",
         "naïve café 🙂"]


def tokenizer_checks(d):
    """tokenizer.json -> tokenizer.bin: decoding must be exact; sentencepiece-style ASCII encoding must match."""
    try:
        from tokenizers import ByteLevelBPETokenizer, SentencePieceBPETokenizer
    except ImportError:
        print("tokenizer checks skipped (pip install tokenizers)")
        return True
    import json
    from hardwire.llm.model import Tokenizer
    ok = True
    for name, cls, kw in (("sentencepiece-style BPE", SentencePieceBPETokenizer, dict(special_tokens=["<unk>", "<s>", "</s>"])),
                          ("byte-level BPE", ByteLevelBPETokenizer, dict(special_tokens=["<|endoftext|>"]))):
        t = cls()
        t.train_from_iterator(CORPUS, vocab_size=300, min_frequency=1, show_progress=False, **kw)
        path = os.path.join(d, name.split()[0])
        os.makedirs(path, exist_ok=True)
        t.save(os.path.join(path, "tokenizer.json"))
        bos = 1 if cls is SentencePieceBPETokenizer else 0
        json.dump(dict(architectures=["LlamaForCausalLM"], bos_token_id=bos, eos_token_id=bos + 1),
                  open(os.path.join(path, "config.json"), "w"))
        V = t.get_vocab_size()
        out = os.path.join(d, name.split()[0] + ".bin")
        hf.convert_tokenizer(path, out, V, log=lambda *_: None)
        side = json.load(open(os.path.splitext(out)[0] + ".json"))
        Tk = Tokenizer(out, V)
        # the toy sentencepiece-style vocabulary has no byte-fallback tokens (real Llama 2 / Mistral ones
        # do), so it is only checked on text whose characters are all in it
        texts = TEXTS if cls is ByteLevelBPETokenizer else [s for s in TEXTS if s.isascii() and "\n" not in s]
        dec = all(Tk.decode(t.encode(s).ids) == t.decode(t.encode(s).ids) for s in texts)
        ascii_texts = [s for s in texts if s.isascii()]
        same = sum(Tk.encode(s, bos=False) == t.encode(s).ids for s in ascii_texts)
        good = dec and side["bos_id"] == bos and (cls is ByteLevelBPETokenizer or same == len(ascii_texts))
        ok &= good
        print(f"tokenizer, {name}: decode exact {dec}; ASCII prompts encoded identically {same}/{len(ascii_texts)}"
              f"{' (approximate by design)' if cls is ByteLevelBPETokenizer else ''} {'OK' if good else 'FAIL'}")
    return ok


def main(tok=None):
    ok = True
    d = tempfile.mkdtemp(prefix="hf_")
    cases = [("llama", dict(tie_word_embeddings=True), torch.float32, "Llama, tied"),
             ("llama", dict(rope_theta=500000.0, rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0,
              high_freq_factor=4.0, original_max_position_embeddings=8)), torch.float32, "Llama 3 scaled rope, untied"),
             ("mistral", dict(sliding_window=4096), torch.float32, "Mistral"),
             ("mixtral", dict(num_local_experts=4, num_experts_per_tok=2, tie_word_embeddings=True), torch.float32,
              "Mixtral 4 experts top-2, tied"),
             ("llama", dict(tie_word_embeddings=True), torch.bfloat16, "Llama, bf16 checkpoint"),
             ("deepseek_v3", dict(MLA, tie_word_embeddings=True), torch.float32, "DeepSeek-V3 latent attention, tied"),
             ("deepseek_v3", dict(MLA, q_lora_rank=None, rope_interleave=False), torch.float32,
              "DeepSeek-V3 latent attention, no q compression, rotate_half rope, untied")]
    conv = {}
    for i, (kind, kw, dt, label) in enumerate(cases):
        path = os.path.join(d, f"m{i}")
        m = make(kind, path, dt, **kw)
        W = hf.convert(path, 128, log=lambda *_: None)
        npz = os.path.join(d, f"m{i}.npz")
        save_model(npz, W)
        W = load_model(npz)                     # round trip through the .npz format
        err = compare(m, W)
        tol = 2e-2 if dt == torch.bfloat16 else 1e-4
        good = err < tol
        ok &= good
        conv[label] = npz
        print(f"{label}: max |logit difference| / max |logit| = {err:.2e} {'OK' if good else 'FAIL'}")
    # refusals
    for kind, kw, why in (("llama", dict(attention_bias=True), "bias"),
                          ("deepseek_v3", dict(MLA, first_k_dense_replace=1, n_routed_experts=4, num_experts_per_tok=2,
                                               n_group=1, topk_group=1, moe_intermediate_size=32),
                           "DeepSeek-V3 routed experts")):
        path = os.path.join(d, "refuse")
        make(kind, path, **kw)
        try:
            hf.convert(path, 128, log=lambda *_: None)
            print(f"refuse {why}: NOT refused  FAIL")
            ok = False
        except SystemExit as e:
            print(f"refuse {why}: OK ({e})")
    ok &= tokenizer_checks(d)
    if tok:
        from hardwire.llm.intmodel import Params
        from hardwire.llm.run_chip import build, golden_run, simulate
        for label in ("Llama, tied", "Llama 3 scaled rope, untied", "Mixtral 4 experts top-2, tied",
                      "DeepSeek-V3 latent attention, tied",
                      "DeepSeek-V3 latent attention, no q compression, rotate_half rope, untied"):
            out = tempfile.mkdtemp(prefix="hfchip_")
            W, Tk, q, im = build(conv[label], tok, out, Params(), nb=4, ap=2)
            gold = golden_run(q, [1], 8)
            chip, _ = simulate(out, im, [1], 8)
            mism = sum(1 for g, c in zip(gold, chip) if g != c[:3]) + abs(len(gold) - len(chip))
            fl = FloatLlama(W)
            ftoks = [int(np.argmax(fl.forward(t, p))) for p, t in enumerate([1] + [g[1] for g in gold[:-1]])]
            agree = np.mean([a == g[1] for a, g in zip(ftoks, gold)])
            ok &= mism == 0
            print(f"chip RTL, {label}: {len(chip)} tokens {'bit-exact' if mism == 0 else f'{mism} MISMATCHES'}; "
                  f"integer model agrees with float on {100 * agree:.0f}% of next tokens")
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
