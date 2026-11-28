"""The ONNX importer must reproduce onnxruntime exactly (float), incl. conv/BN/pool folding."""
import os, sys, tempfile
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hardwire.frontends import load_onnx


def make_cnn(path, rng):
    init = lambda n, a: numpy_helper.from_array(a.astype(np.float32), n)
    W1 = rng.normal(0, 0.5, (4, 1, 3, 3)); b1 = rng.normal(0, 0.1, 4)
    g = rng.uniform(0.5, 1.5, 4); be = rng.normal(0, 0.1, 4); mu = rng.normal(0, 0.1, 4); var = rng.uniform(0.5, 2, 4)
    W2 = rng.normal(0, 0.3, (6, 4, 3, 3))
    Wf = rng.normal(0, 0.3, (24, 10)); bf = rng.normal(0, 0.1, 10)
    nodes = [
        helper.make_node("Sub", ["x", "mean"], ["x1"]),
        helper.make_node("Div", ["x1", "std"], ["x2"]),
        helper.make_node("Conv", ["x2", "W1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c1", "g", "be", "mu", "var"], ["bn"], epsilon=1e-5),
        helper.make_node("Relu", ["bn"], ["r1"]),
        helper.make_node("AveragePool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p1", "W2"], ["c2"], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("Flatten", ["r2"], ["f"]),
        helper.make_node("MatMul", ["f", "Wf"], ["mm"]),
        helper.make_node("Add", ["mm", "bf"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["y"]),
    ]
    inits = [init("mean", np.array(0.5)), init("std", np.array(0.25)), init("W1", W1), init("b1", b1),
             init("g", g), init("be", be), init("mu", mu), init("var", var), init("W2", W2),
             init("Wf", Wf), init("bf", bf)]
    gph = helper.make_graph(nodes, "cnn", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])],
                            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])], inits)
    m = helper.make_model(gph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def test_cnn_matches_onnxruntime():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cnn.onnx")
        make_cnn(p, rng)
        fm = load_onnx(p)
        print(fm.summary())
        sess = ort.InferenceSession(p)
        X = rng.uniform(0, 1, (50, 1, 8, 8)).astype(np.float32)
        ref = np.concatenate([sess.run(None, {"x": X[i:i + 1]})[0] for i in range(len(X))])
        logits = fm.forward(X.reshape(50, -1))
        e = np.exp(logits - logits.max(1, keepdims=True)); prob = e / e.sum(1, keepdims=True)
        err = np.abs(prob - ref).max()
        print("max abs error vs onnxruntime:", err)
        assert err < 1e-5
        assert len(fm.layers) == 3   # conv+BN, pool+conv, matmul+add folded into 3 layers


if __name__ == "__main__":
    test_cnn_matches_onnxruntime()
    print("OK")
