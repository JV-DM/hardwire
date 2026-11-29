"""Quality of a (quantized) model on held-out text.

perplexity  : exp(mean negative log-likelihood of the actual next token), batched in JAX
              with the model's exact (snapped) weights
agreement   : teacher-forced top-1 agreement with the float teacher, computed
              with the chip's integer arithmetic (IntLlama)
"""
from __future__ import annotations

import numpy as np


def perplexity(model_bin, seqs, bits=None, max_len=256):
    import jax
    import jax.numpy as jnp

    from .model import load_llama2c
    from .qat import MATS, build
    W = load_llama2c(model_bin)
    fwd = jax.jit(build(W.cfg), static_argnums=(2,))
    p = {k: jnp.asarray(getattr(W, k)) for k in ["tok_emb", "rms_att", "rms_ffn", "rms_final"] + list(MATS)}
    nll, n = 0.0, 0
    for s in seqs:
        s = np.array(s[:max_len + 1])
        lg = fwd(p, jnp.asarray(s[None, :-1]), bits)[0]
        lp = jax.nn.log_softmax(lg, -1)
        nll += float(-jnp.sum(lp[jnp.arange(len(s) - 1), s[1:]]))
        n += len(s) - 1
    return float(np.exp(nll / n))


def int_agreement(teacher_bin, student_bin, seqs, wb, tok_bin, max_len=128):
    from .intmodel import IntLlama, Params
    from .model import FloatLlama, Tokenizer, load_llama2c
    Wt, Ws = load_llama2c(teacher_bin), load_llama2c(student_bin)
    T = Tokenizer(tok_bin, Ws.cfg.vocab_size)
    q = IntLlama(Ws, [[1], T.encode("Tom and"), T.encode("The dog")], Params(WB=wb))
    agree = tot = 0
    for s in seqs:
        f = FloatLlama(Wt)
        q.reset()
        for pos in range(min(len(s), max_len) - 1):
            a = np.argmax(f.forward(s[pos], pos))
            b = np.argmax(q.step(s[pos], pos))
            agree += int(a == b)
            tot += 1
    return agree / tot, q
