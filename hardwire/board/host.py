"""Run a hardwire board from the computer: text in, text out over the board's USB serial port.

    hardwire run-board MODEL_TOKENIZER --port /dev/ttyACM0 --prompt "Once upon a time" --steps 200

The board firmware (hardwire/board/firmware/main.py) answers one line per token; this program does
the tokenizing, feeds the prompt, then feeds every generated token back (greedy decoding, exactly
what the chip computes). `--sim MODEL` replaces the board by the integer model behind the same
register protocol, which is how the firmware and this program are tested without hardware.
"""
from __future__ import annotations

import argparse
import sys
import time


class SerialBoard:
    def __init__(self, port, baud=115200, timeout=30.0):
        import serial               # pyserial
        self.s = serial.Serial(port, baud, timeout=timeout)

    def ask(self, line: str) -> str:
        self.s.write((line + "\n").encode())
        r = self.s.readline().decode().strip()
        if not r:
            raise TimeoutError(f"no answer to {line!r}")
        return r


class SimBoard:
    """the firmware's Board class driving stand-in dies over a stand-in SPI bus: the dies implement
    the chip's register map with the integer model (one die holds the whole model)"""

    def __init__(self, q, dies=1):
        import importlib.util
        import os
        spec = importlib.util.spec_from_file_location(
            "hw_firmware", os.path.join(os.path.dirname(__file__), "firmware", "main.py"))
        fw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fw)
        self.fw = fw
        bus = _SimBus(q, dies)
        self.board = fw.Board(bus, [_Pin(bus.select, k) for k in range(fw.MAX_DIES)],
                              [_IrqPin(bus, k) for k in range(fw.MAX_DIES)], _Pin(bus.reset, 0))
        self.board.reset()

    def ask(self, line: str) -> str:
        return self.board.handle(line)


class _Pin:
    def __init__(self, f, k):
        self.f, self.k = f, k

    def value(self, v=None):
        if v is not None:
            self.f(self.k, v)


class _IrqPin:
    def __init__(self, bus, k):
        self.bus, self.k = bus, k

    def value(self):
        return 1 if self.k < len(self.bus.dies) and self.bus.dies[self.k]["done"] else 0


class _SimBus:
    """byte-level model of the dies' SPI targets (same command format as the RTL)"""

    def __init__(self, q, n):
        import numpy as np
        self.np = np
        self.q = q
        self.dies = [dict(regs={}, done=0, ctrl=0) for _ in range(n)]
        self.sel = None
        self.rx = b""
        self.last = None

    def reset(self, k, v):
        if v == 0:
            for d in self.dies:
                d.update(regs={}, done=0, ctrl=0)
            self.q.reset()

    def select(self, k, v):
        if v == 0:
            self.sel, self.rx = k, b""
        else:
            if self.sel is not None and self.sel < len(self.dies) and len(self.rx) == 6 and self.rx[0] == 1:
                self._write(self.sel, self.rx[1], int.from_bytes(self.rx[2:6], "big"))
            self.sel = None

    def write(self, data):
        self.rx += bytes(data)

    def read(self, n, fill=0):
        if self.sel is None or self.sel >= len(self.dies) or len(self.rx) != 2 or self.rx[0] != 2:
            return bytes(n)                      # nobody drives MISO
        return self._read(self.sel, self.rx[1]).to_bytes(4, "big")[:n]

    def _read(self, k, a):
        d = self.dies[k]
        r = d["regs"]
        return {0: 0x48570001, 1: d["ctrl"] & 6, 4: d["done"] << 1, 5: r.get("tok_out", 0),
                6: r.get("best", 0) & 0xFFFFFFFF, 7: (r.get("best", 0) >> 32) & 0xFFFFFFFF,
                8: r.get("cycles", 0), 9: (4 << 24) | self.q.W.cfg.dim, 10: 0}.get(a, r.get(a, 0))

    def _write(self, k, a, v):
        d = self.dies[k]
        if a == 1:
            d["ctrl"] = v
            d["done"] = 0
            if v & 1:
                self._run(k)
        else:
            d["regs"][a] = v

    def _run(self, k):
        # the whole chain in one step: die 0 got the token, the last die raises done
        r0 = self.dies[0]["regs"]
        lg = self.q.step(r0.get(2, 0), r0.get(3, 0))
        a = int(self.np.argmax(lg))
        last = self.dies[-1]
        last["regs"]["tok_out"] = a
        last["regs"]["best"] = int(lg[a]) & ((1 << 48) - 1)
        for d in self.dies:
            d["regs"]["cycles"] = 1
        last["done"] = 1


def generate(board, T, prompt: str, steps: int, log=print):
    r = board.ask("I")
    log(f"board: {r}")
    toks = T.encode(prompt) if prompt else [T.bos]
    cur, out, t0 = toks[0], [], time.time()
    for pos in range(steps):
        f = board.ask(f"T {cur} {pos}").split()
        if f[0] != "R":
            raise RuntimeError(f"board error: {' '.join(f)}")
        nxt = int(f[1])
        if pos < len(toks) - 1:
            cur = toks[pos + 1]
        else:
            cur = nxt
            out.append(nxt)
            if nxt == T.eos:
                break
    dt = time.time() - t0
    return T.decode(toks[1:] + out) if len(toks) > 1 else T.decode(out), dt


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hardwire run-board", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tokenizer")
    ap.add_argument("--port", help="the board's serial port (e.g. /dev/ttyACM0, COM5)")
    ap.add_argument("--sim", metavar="MODEL", help="no board: the integer model behind the same protocol")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--vocab", type=int, default=512, help="vocabulary size of the model on the board")
    a = ap.parse_args(argv)
    from ..llm.model import Tokenizer, load_model
    if a.sim:
        from ..llm.intmodel import IntLlama
        W = load_model(a.sim)
        T = Tokenizer(a.tokenizer, W.cfg.vocab_size)
        q = IntLlama(W, [[T.bos], T.encode("Tom and"), T.encode("The dog")])
        board = SimBoard(q)
    elif a.port:
        T = Tokenizer(a.tokenizer, a.vocab)
        board = SerialBoard(a.port)
    else:
        raise SystemExit("--port or --sim is required")
    text, dt = generate(board, T, a.prompt, a.steps)
    print(text)
    print(f"[{a.steps} steps in {dt:.1f} s]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
