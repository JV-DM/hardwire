"""Random networks of many shapes/settings: generated hardware must be bit-exact."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.ir import Dense, FloatModel
from hardwire.quantize import quantize
from hardwire import verilog, sim, tinytapeout
from hardwire.verilog import csd


def test_csd():
    for n in range(-5000, 5000):
        assert sum(s * (1 << k) for s, k in csd(n)) == n
        d = csd(n)
        ks = [k for _, k in d]
        assert all(b - a >= 2 for a, b in zip(ks, ks[1:]))   # non-adjacent form


def rand_model(rng):
    nl = rng.integers(1, 4)
    sizes = [int(rng.integers(1, 12)) for _ in range(nl + 1)]
    sizes[-1] = max(2, sizes[-1])
    layers = []
    for i in range(nl):
        W = rng.normal(0, 1, (sizes[i + 1], sizes[i])) * (rng.uniform(size=(sizes[i + 1], sizes[i])) > 0.3)
        if rng.uniform() < 0.3:
            W[0] = 0                                    # dead neuron
        b = rng.normal(0, 1, sizes[i + 1]) * rng.choice([0, 1, 5])
        layers.append(Dense(W, b, relu=bool(i < nl - 1 and rng.uniform() < 0.8)))
    return FloatModel(layers, (sizes[0],))


def run_one(seed, d):
    rng = np.random.default_rng(seed)
    fm = rand_model(rng)
    wb = int(rng.choice([2, 3, 4, 6, 8]))
    rq = str(rng.choice(["mult", "shift"]))
    mb = int(rng.choice([4, 12]))
    qm = quantize(fm, rng.normal(0, 2, (64, fm.n_in)), wbits=wb, requant=rq, mbits=mb)
    xs = np.concatenate([rng.integers(-128, 128, (40, qm.n_in)), np.full((1, qm.n_in), -128),
                         np.full((1, qm.n_in), 127), np.zeros((1, qm.n_in), int)])
    res = []
    for arch in ("parallel", "folded", "folded_prog"):
        sd = os.path.join(d, f"s{seed}_{arch}")
        os.makedirs(sd)
        if arch == "parallel":
            v, meta = verilog.gen_parallel(qm)
        else:
            v, meta = verilog.gen_folded(qm, programmable=arch == "folded_prog")
        open(os.path.join(sd, "core.v"), "w").write(v)
        n = sim.write_vectors(qm, xs, sd, meta)
        if meta.get("prog_tables"):
            pt = meta["prog_tables"]
            open(os.path.join(sd, "prog_ent.hex"), "w").writelines(f"{w:x}\n" for w in pt["ent"])
            open(os.path.join(sd, "prog_neu.hex"), "w").writelines(f"{w:x}\n" for w in pt["neu"])
        open(os.path.join(sd, "tb.v"), "w").write(sim.gen_core_tb(qm, meta, n, stream=arch == "parallel"))
        r = sim.run_iverilog(sd, ["core.v", "tb.v"], "tb")
        if arch == "folded":
            top = "tt_um_test"
            open(os.path.join(sd, "project.v"), "w").write(tinytapeout.gen_wrapper(qm, top))
            open(os.path.join(sd, "tb_tt.v"), "w").write(sim.gen_tt_tb(qm, top, n, meta["latency"]))
            r2 = sim.run_iverilog(sd, ["core.v", "project.v", "tb_tt.v"], "tb_tt")
            assert r2.get("ok"), (seed, "pins", r2)
        assert r.get("ok"), (seed, arch, wb, rq, r)
        res.append(arch)
    return [l.n_in for l in qm.layers] + [qm.n_out], wb, rq


def test_random(n=30):
    with tempfile.TemporaryDirectory() as d:
        for seed in range(n):
            print(seed, run_one(seed, d), flush=True)


if __name__ == "__main__":
    test_csd()
    test_random(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
    print("ALL OK")
