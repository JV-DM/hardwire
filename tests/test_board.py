"""Board compiler checks that need KiCad but no autorouter (seconds, not minutes):

  * the circuit for 1, 2 and 4 dies: every chip pin on the intended net, link chain closed
  * a 10-die board of big BGA dies (snake grid, regulator per die, shift-register chip selects)
  * placement without overlaps, plane fan-out reaches every supply pad
  * KiCad opens the board; the schematic's netlist (exported by KiCad) equals the board's
  * the board firmware + host program generate the same text as the integer model
    (firmware logic over a stand-in SPI bus, see hardwire/board/host.py)

usage: python tests/test_board.py stories260K.bin tok512.bin
"""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hardwire.board import design, pcb, sch, flow
from hardwire.llm.chiptop import pad_list


def check_board(n, out):
    spec = dict(name="t", dies=n, pads=pad_list(4), die_mm=2.0, clock_mhz=25, core_amps_per_die=0.3, lanes=4)
    B = design.build(spec)
    B.name = f"t{n}"
    pcb.place(B)
    boxes = []
    for i, p in enumerate(B.parts):
        x, y, r = B.pos[i]
        e = pcb.Placer.extent(p.footprint, r)
        boxes.append((x + e[0], y + e[1], x + e[2], y + e[3], p.refdes))
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            A, C = boxes[a], boxes[b]
            assert A[2] <= C[0] or C[2] <= A[0] or A[3] <= C[1] or C[3] <= A[1], (A[4], C[4])
    nets = {}
    for p in B.parts:
        for pad, net in p.nets.items():
            nets.setdefault(net, []).append((p.refdes, p.value, pad))
    chips = [p for p in B.parts if p.value == "hardwire"]
    assert len(chips) == n
    for k in range(n + 1):               # every link hop has exactly one driver pin and one receiver pin
        for s in ("STROBE", "VALID", "D0", "D3"):
            ends = [x for x in nets[f"LINK{k}_{s}"]]
            assert len(ends) == 2, (k, s, ends)
    assert len(nets["SCK"]) == n + 1 and len(nets["MISO"]) == n + 1
    fo = pcb.fanout(B, {m: i + 1 for i, m in enumerate(B.nets())})
    assert not fo["failed"], fo
    pcb.write_project(os.path.join(out, B.name + ".kicad_pro"), B.name)
    pcb.write_pcb(B, os.path.join(out, B.name + ".kicad_pcb"), outer_gnd=True)
    sch.write_sch(B, os.path.join(out, B.name + ".kicad_sch"), B.name)
    r = subprocess.run([flow.KICAD_PY, "-c", f"import pcbnew; b = pcbnew.LoadBoard({os.path.join(out, B.name + '.kicad_pcb')!r}); "
                        "print(len(b.GetFootprints()), b.GetCopperLayerCount())"], capture_output=True, text=True)
    assert r.stdout.split() == [str(len(B.parts)), "4"], r.stderr[-500:]
    par = flow.netlist_parity(out, B.name, B)
    assert par["mismatches"] == 0, par
    print(f"{n} die(s): {len(B.parts)} parts, {len(B.nets())} nets, {B.size[0]:.0f} x {B.size[1]:.0f} mm, "
          f"{fo['vias']} plane vias, schematic = board on {par['pins_checked']} pins")


def check_big(n, out):
    """every die of a system on one board: BGAs on a snake grid, POL regulator per die, 595 chip selects"""
    B = design.build_big(dict(name="big", dies=n, lanes=64, chip_w=10.0, core_v=0.75, clock_mhz=100))
    B.name = f"big{n}"
    pcb.place_big(B)
    boxes = []
    for i, p in enumerate(B.parts):
        x, y, r = B.pos[i]
        e = pcb.Placer.extent(p.footprint, r)
        boxes.append((x + e[0], y + e[1], x + e[2], y + e[3], p.refdes))
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            A, C = boxes[a], boxes[b]
            assert A[2] <= C[0] or C[2] <= A[0] or A[3] <= C[1] or C[3] <= A[1], (A[4], C[4])
    # link out of die k lines up with link in of die k+1 (same row: same y for every lane)
    pads = {(B.parts[q["i"]].refdes, q["pad"].num): q for q in pcb._abs_pads(B)}
    chips = [p for p in B.parts if p.value == "hardwire"]
    for k in range(n - 1):
        a, b = chips[k], chips[k + 1]
        ya, yb = B.pos[B.parts.index(a)][1], B.pos[B.parts.index(b)][1]
        if abs(ya - yb) > 1:
            continue                                     # row turn
        ta = {nm: num for num, nm in a.pins}
        rb = {nm: num for num, nm in b.pins}
        for s in ("tx_d0", "tx_d40", "tx_strobe"):
            assert abs(pads[(a.refdes, ta[s])]["y"] - pads[(b.refdes, rb["rx" + s[2:]])]["y"]) < 1e-6
    regs = [p for p in B.parts if p.value == "74HC595"]
    assert len(regs) == -(-n // 8)
    lk = pcb.link_route(B, {m: i + 1 for i, m in enumerate(B.nets())})
    assert not lk["skipped"] and lk["straight"] + lk["turns"] == 66 * (n - 1), lk
    # every lane of a hop arrives within a few ps of the others (1.5 GHz: 667 ps per bit)
    assert lk["skew_ps_turn"] < 20 and lk["skew_ps_straight"] < 20, lk
    fo = pcb.fanout(B, {m: i + 1 for i, m in enumerate(B.nets())})
    assert not fo["failed"], fo["failed"][:5]
    from hardwire.board import gridroute
    gr = gridroute.route_board(B, {m: i + 1 for i, m in enumerate(B.nets())}, skip=B.link_nets, log=lambda *a: None)
    assert not gr["failed"], gr
    pcb.write_project(os.path.join(out, B.name + ".kicad_pro"), B.name)
    pcb.write_pcb(B, os.path.join(out, B.name + ".kicad_pcb"), B.grid_sexpr, outer_gnd=True)
    sch.write_sch(B, os.path.join(out, B.name + ".kicad_sch"), B.name)
    r = subprocess.run([flow.KICAD_PY, "-c", f"import pcbnew; b = pcbnew.LoadBoard({os.path.join(out, B.name + '.kicad_pcb')!r}); "
                        "print(len(b.GetFootprints()), b.GetCopperLayerCount())"], capture_output=True, text=True)
    assert r.stdout.split() == [str(len(B.parts)), "10"], r.stderr[-500:]
    par = flow.netlist_parity(out, B.name, B)
    assert par["mismatches"] == 0, par
    print(f"{n} dies on one board: {len(B.parts)} parts, {B.size[0]:.0f} x {B.size[1]:.0f} mm, 10 layers, "
          f"{fo['vias']} plane vias, links aligned, {gr['routed']} nets grid-routed, "
          f"schematic = board on {par['pins_checked']} pins")


def check_firmware(model, tok):
    from hardwire.board.host import SimBoard, generate
    from hardwire.llm.model import Tokenizer, load_model
    from hardwire.llm.intmodel import IntLlama
    W = load_model(model)
    T = Tokenizer(tok, W.cfg.vocab_size)
    calib = [[T.bos], T.encode("Tom and"), T.encode("The dog")]
    q = IntLlama(W, calib)
    text, _ = generate(SimBoard(q, dies=3), T, "Once upon a time", 60, log=lambda *a: None)
    q2 = IntLlama(W, calib)
    toks, cur = T.encode("Once upon a time"), None
    out, cur = [], toks[0]
    for pos in range(60):
        lg = q2.step(cur, pos)
        a = int(np.argmax(lg))
        if pos < len(toks) - 1:
            cur = toks[pos + 1]
        else:
            cur = a
            out.append(a)
            if a == T.eos:
                break
    assert text == T.decode(toks[1:] + out), (text, T.decode(toks[1:] + out))
    print(f"firmware + host over the register protocol: {text[:60]!r}... = integer model")


def main(model, tok):
    with tempfile.TemporaryDirectory() as d:
        for n in (1, 2, 4):
            check_board(n, d)
        check_big(10, d)
    check_firmware(model, tok)


if __name__ == "__main__":
    main(*sys.argv[1:])
