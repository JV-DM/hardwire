"""Random multi-head latent attention models for the tests (DeepSeek-V3 layout, small sizes)."""
import numpy as np

from hardwire.llm.model import LlamaConfig, LlamaWeights, save_model


def random_mla(path, dim=64, hid=96, layers=2, heads=4, vocab=512, seq=64, q_lora=32, kv_lora=32, rope=16,
               nope=16, vd=16, E=0, k=0, shared=0, seed=0, first_dense=0, moe_hid=0, router="softmax",
               norm_topk=True, n_group=1, topk_group=1, route_scale=1.0, bias=0.0):
    rng = np.random.default_rng(seed)
    f = lambda *s: (rng.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    d = dict(tok_emb=f(vocab, dim), rms_att=1 + 0.1 * f(layers, dim), rms_ffn=1 + 0.1 * f(layers, dim),
             wkva=f(layers, kv_lora + rope, dim), kv_norm=1 + 0.1 * f(layers, kv_lora),
             wkvb=f(layers, heads * (nope + vd), kv_lora), wo=f(layers, dim, heads * vd), rms_final=1 + 0.1 * f(dim))
    if q_lora:
        d.update(wqa=f(layers, q_lora, dim), q_norm=1 + 0.1 * f(layers, q_lora),
                 wqb=f(layers, heads * (nope + rope), q_lora))
    else:
        d["wqb"] = f(layers, heads * (nope + rope), dim)
    if E:
        m, eh = layers - first_dense, moe_hid or hid
        d.update(w1=f(m, E, eh, dim), w2=f(m, E, dim, eh), w3=f(m, E, eh, dim), wr=f(m, E, dim))
        if shared:
            d.update(ws1=f(m, shared, eh, dim), ws2=f(m, shared, dim, eh), ws3=f(m, shared, eh, dim))
        if first_dense:
            d.update(dw1=f(first_dense, hid, dim), dw2=f(first_dense, dim, hid), dw3=f(first_dense, hid, dim))
        if bias:
            d["rbias"] = (bias * rng.standard_normal((m, E))).astype(np.float32)
    else:
        d.update(w1=f(layers, hid, dim), w2=f(layers, dim, hid), w3=f(layers, hid, dim))
    d["wcls"] = d["tok_emb"]
    cfg = LlamaConfig(dim, hid, layers, heads, heads, vocab, seq, n_experts=E, top_k=k, n_shared=shared,
                      q_lora=q_lora, kv_lora=kv_lora, rope_dim=rope, nope_dim=nope, v_dim=vd, first_dense=first_dense,
                      moe_hidden=moe_hid, router=router, norm_topk=norm_topk, n_group=n_group, topk_group=topk_group,
                      route_scale=route_scale)
    save_model(path, LlamaWeights(cfg, d))
    return path
