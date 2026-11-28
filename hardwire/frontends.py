"""Model importers: ONNX graphs and plain weight files (.npz / PyTorch-style).

All linear operations between two ReLUs (Gemm, MatMul, Conv, Add/Sub/Mul/Div by
constants, BatchNorm, average pooling, flatten/reshape) are folded exactly
into ONE dense layer, so the chip only implements what is mathematically
needed.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import numpy as np

from .ir import Dense, FloatModel, conv2d_to_dense


class UnsupportedModel(Exception):
    pass


class _Affine:
    """Pending affine map y = A @ x + c on flattened tensors (A=None: identity)."""

    def __init__(self, n: int):
        self.n_in = n
        self.A: Optional[np.ndarray] = None
        self.c = np.zeros(n)

    @property
    def n_out(self):
        return self.n_in if self.A is None else self.A.shape[0]

    def is_identity(self):
        return self.A is None and not np.any(self.c)

    def matrix(self):
        return np.eye(self.n_in) if self.A is None else self.A

    def left(self, M: np.ndarray, bias: Optional[np.ndarray] = None):
        """y <- M @ y + bias"""
        self.A = M.copy() if self.A is None else M @ self.A
        self.c = M @ self.c
        if bias is not None:
            self.c = self.c + bias

    def add(self, k):
        self.c = self.c + np.broadcast_to(k, self.c.shape)

    def scale(self, k):
        k = np.broadcast_to(np.asarray(k, dtype=np.float64), (self.n_out,))
        self.A = np.diag(k) if self.A is None else (k[:, None] * self.A)
        self.c = self.c * k


class _Builder:
    def __init__(self, input_shape):
        self.input_shape = tuple(int(s) for s in input_shape)
        self.shape = self.input_shape
        self.layers = []
        self.aff = _Affine(int(np.prod(self.shape)))

    def emit(self, relu: bool, name: str):
        if self.aff.is_identity() and relu and self.layers and not self.layers[-1].relu:
            self.layers[-1].relu = True          # ReLU directly after a layer
        elif self.aff.is_identity() and relu and self.layers and self.layers[-1].relu:
            pass                                 # ReLU(ReLU(x)) == ReLU(x)
        else:
            self.layers.append(Dense(self.aff.matrix(), self.aff.c.copy(), relu, name))
        self.aff = _Affine(int(np.prod(self.shape)))

    def broadcast_const(self, k: np.ndarray) -> np.ndarray:
        """Broadcast an ONNX constant against the current (batched) tensor shape."""
        k = np.asarray(k, dtype=np.float64)
        full = (1,) + tuple(self.shape)
        try:
            return np.broadcast_to(k, full).reshape(-1)
        except ValueError:
            return np.broadcast_to(k, tuple(self.shape)).reshape(-1)

    def finish(self, source):
        if not self.aff.is_identity() or not self.layers:
            self.emit(False, "out")
        return FloatModel(self.layers, self.input_shape, source)


# --------------------------------------------------------------------------- ONNX

def load_onnx(path: str) -> FloatModel:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(path)
    try:
        m = onnx.shape_inference.infer_shapes(m)
    except Exception:
        pass
    g = m.graph
    consts: Dict[str, np.ndarray] = {i.name: numpy_helper.to_array(i).astype(np.float64)
                                     for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t).astype(np.float64)

    inputs = [i for i in g.input if i.name not in consts]
    if len(inputs) != 1:
        raise UnsupportedModel("model must have exactly one (non-weight) input")
    dims = [d.dim_value for d in inputs[0].type.tensor_type.shape.dim]
    in_shape = tuple(d for d in dims[1:]) if len(dims) > 1 else tuple(dims)
    if any(d <= 0 for d in in_shape):
        raise UnsupportedModel(f"input needs a fixed shape, got {dims}")

    B = _Builder(in_shape)
    cur = inputs[0].name

    def attr(node, name, default=None):
        for a in node.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return default

    for node in g.node:
        op = node.op_type
        if op == "Constant":
            continue
        data_in = [i for i in node.input if i and i not in consts]
        if data_in != [cur]:
            raise UnsupportedModel(
                f"node {node.name or op} ({op}) is not a simple chain: only sequential "
                f"feed-forward models are supported (no residual / multi-input nodes)")
        params = [consts[i] for i in node.input[1:] if i in consts]

        if op in ("Flatten", "Reshape", "Identity", "Dropout", "Squeeze", "Unsqueeze", "Cast"):
            B.shape = (int(np.prod(B.shape)),) if op in ("Flatten", "Reshape") else B.shape
            if op == "Reshape":
                tgt = [int(v) for v in params[0]] if params else [-1]
                tgt = tgt[1:] if len(tgt) > 1 else tgt
                n = int(np.prod(B.shape))
                tgt = [n // int(np.prod([t for t in tgt if t != -1])) if t == -1 else t for t in tgt]
                B.shape = tuple(tgt)
        elif op == "Gemm":
            if attr(node, "transA", 0):
                raise UnsupportedModel("Gemm with transA=1")
            Wt = params[0]
            if not attr(node, "transB", 0):
                Wt = Wt.T                      # -> (out, in)
            Wt = Wt * attr(node, "alpha", 1.0)
            bias = params[1].reshape(-1) * attr(node, "beta", 1.0) if len(params) > 1 else None
            if bias is not None and bias.size == 1:
                bias = np.full(Wt.shape[0], bias.item())
            B.shape = (int(np.prod(B.shape)),)
            B.aff.left(Wt, bias)
            B.shape = (Wt.shape[0],)
        elif op == "MatMul":
            Wm = params[0]                      # (in, out)
            B.shape = (int(np.prod(B.shape)),)
            B.aff.left(Wm.T)
            B.shape = (Wm.shape[1],)
        elif op == "Conv":
            if len(B.shape) != 3:
                raise UnsupportedModel("Conv expects a CHW input")
            Wc = params[0]
            if Wc.ndim != 4:
                raise UnsupportedModel("only 2-D convolutions are supported")
            bc = params[1] if len(params) > 1 else None
            pads = attr(node, "pads", [0, 0, 0, 0])
            if attr(node, "auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET", b"VALID", "VALID"):
                raise UnsupportedModel("auto_pad SAME is not supported; export with explicit pads")
            Wd, bd, out_chw = conv2d_to_dense(
                Wc, bc, B.shape, tuple(attr(node, "strides", [1, 1])),
                (pads[0], pads[1], pads[2], pads[3]), tuple(attr(node, "dilations", [1, 1])),
                attr(node, "group", 1))
            B.aff.left(Wd, bd)
            B.shape = out_chw
        elif op in ("AveragePool", "GlobalAveragePool"):
            if len(B.shape) != 3:
                raise UnsupportedModel(f"{op} expects a CHW input")
            C, H, W = B.shape
            if op == "GlobalAveragePool":
                k, s, p = (H, W), (1, 1), (0, 0, 0, 0)
            else:
                k = tuple(attr(node, "kernel_shape"))
                s = tuple(attr(node, "strides", list(k)))
                p = tuple(attr(node, "pads", [0, 0, 0, 0]))
                if any(p) and not attr(node, "count_include_pad", 0):
                    raise UnsupportedModel("padded AveragePool needs count_include_pad=1")
            Wk = np.zeros((C, C, k[0], k[1]))
            for c in range(C):
                Wk[c, c] = 1.0 / (k[0] * k[1])
            Wd, bd, out_chw = conv2d_to_dense(Wk, None, B.shape, s, p)
            B.aff.left(Wd, bd)
            B.shape = out_chw
        elif op == "BatchNormalization":
            gamma, beta, mean, var = params[:4]
            eps = attr(node, "epsilon", 1e-5)
            k = gamma / np.sqrt(var + eps)
            per = int(np.prod(B.shape[1:])) if len(B.shape) == 3 else 1
            B.aff.scale(np.repeat(k, per))
            B.aff.add(np.repeat(beta - mean * k, per))
        elif op in ("Add", "Sub", "Mul", "Div"):
            if len(params) != 1:
                raise UnsupportedModel(f"{op} must have one constant operand")
            k = B.broadcast_const(params[0])
            const_first = node.input[0] in consts
            if op == "Add":
                B.aff.add(k)
            elif op == "Sub":
                if const_first:
                    B.aff.scale(-1.0)
                    B.aff.add(k)
                else:
                    B.aff.add(-k)
            elif op == "Mul":
                B.aff.scale(k)
            elif op == "Div":
                if const_first:
                    raise UnsupportedModel("const / x is not linear")
                B.aff.scale(1.0 / k)
        elif op == "Relu":
            B.emit(True, f"dense{len(B.layers)}")
        elif op in ("Softmax", "LogSoftmax", "ArgMax"):
            pass        # monotonic: the chip outputs the argmax of the logits directly
        else:
            raise UnsupportedModel(
                f"operator '{op}' is not supported yet (supported: Gemm, MatMul, Conv, Relu, "
                f"Add/Sub/Mul/Div by constants, BatchNormalization, AveragePool, "
                f"GlobalAveragePool, Flatten, Reshape, Dropout, Softmax)")
        cur = node.output[0]
    return B.finish(path)


# --------------------------------------------------------------------------- weight files

def load_weights(path: str, relu_all_but_last: bool = True) -> FloatModel:
    """Plain MLP weight files.

    Accepted layouts (npz or a PyTorch state_dict saved with torch.save):
      * W0, b0, W1, b1, ...          (W has shape (out, in))
      * <prefix>.weight, <prefix>.bias pairs in order (nn.Sequential / state_dict)
    ReLU is applied after every layer except the last (override with an
    optional boolean array 'relu').
    """
    if path.endswith((".pt", ".pth")):
        import torch
        sd = torch.load(path, map_location="cpu")
        if hasattr(sd, "state_dict"):
            sd = sd.state_dict()
        d = {k: v.detach().cpu().numpy() for k, v in sd.items()}
    else:
        d = dict(np.load(path))
    Ws, bs = [], []
    if "W0" in d:
        i = 0
        while f"W{i}" in d:
            Ws.append(d[f"W{i}"])
            bs.append(d.get(f"b{i}", np.zeros(d[f"W{i}"].shape[0])))
            i += 1
    else:
        keys = [k for k in d if k.endswith(".weight")]
        for k in keys:
            if d[k].ndim != 2:
                raise UnsupportedModel(f"{k} is not a dense layer; export the model to ONNX instead")
            Ws.append(d[k])
            bk = k[: -len("weight")] + "bias"
            bs.append(d.get(bk, np.zeros(d[k].shape[0])))
    if not Ws:
        raise UnsupportedModel("no weights found (expected W0/b0... or *.weight/*.bias)")
    relu = list(d["relu"].astype(bool)) if "relu" in d else \
        [relu_all_but_last and i < len(Ws) - 1 for i in range(len(Ws))]
    layers = [Dense(np.asarray(W, np.float64), np.asarray(b, np.float64).reshape(-1), r, f"dense{i}")
              for i, (W, b, r) in enumerate(zip(Ws, bs, relu))]
    for a, b in zip(layers, layers[1:]):
        if a.n_out != b.n_in:
            raise UnsupportedModel(f"layer size mismatch {a.n_out} -> {b.n_in}")
    return FloatModel(layers, (layers[0].n_in,), path)


def load_model(path: str) -> FloatModel:
    if path.endswith(".onnx"):
        return load_onnx(path)
    if path.endswith((".npz", ".pt", ".pth")):
        return load_weights(path)
    raise UnsupportedModel("unknown model format (use .onnx, .npz, .pt or .pth)")
