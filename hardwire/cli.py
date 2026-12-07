"""hardwire: turn trained neural-network weights into a chip design.

Commands
  hardwire chip  MODEL.bin TOKENIZER.bin -o DIR   LLM -> verified chip package (RTL, ROM layouts, reports)
  hardwire plan  MODEL [--node n5]                how many chips, how big, how fast (any size, up to 1T+)
  hardwire run   MODEL.bin TOKENIZER.bin          generate text on the simulated chip and compare
  hardwire net   MODEL.onnx|.npz -o DIR           small classifier network -> fully hardwired chip / Tiny Tapeout
  hardwire convert HF_DIR OUT.npz|OUT_DIR [--tokenizer T.bin]   Hugging Face checkpoint -> hardwire model
  hardwire system MODEL TOKENIZER -o DIR [--node n3 | --dies N] [--emulate]   multi-die system
  hardwire layout MODEL.bin TOKENIZER.bin -o DIR --platform ORFS_IHP   full-chip layout: pads, macros, GDSII, DRC
  hardwire board  [LAYOUT_DIR] -o DIR [--dies N]   KiCad board: schematic, routed PCB, DRC, Gerbers, BOM
  hardwire run-board TOKENIZER.bin --port PORT     generate text on a real board over USB

Run `hardwire COMMAND --help` for the options of each command.
"""
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "chip":
        from .llm.package import main as m
    elif cmd == "plan":
        from .llm.multichip import main as m
    elif cmd == "run":
        from .llm.run_chip import main as m
    elif cmd == "net":
        from .compile import main as m
    elif cmd == "system":
        from .llm.system import main as m
    elif cmd == "layout":
        from .llm.fullchip import main as m
    elif cmd == "board":
        from .board.flow import main as m
    elif cmd == "run-board":
        from .board.host import main as m
    elif cmd == "convert":
        from .llm.hf import main as hf_main
        return hf_main(["convert"] + rest)
    else:                                 # backwards compatible: `hardwire model.onnx ...`
        from .compile import main as m
        rest = argv
    return m(rest)


if __name__ == "__main__":
    raise SystemExit(main())
