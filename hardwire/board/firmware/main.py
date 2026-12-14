# hardwire board firmware (MicroPython on the RP2040)
#
# Copy this file to the board as main.py (for example: mpremote cp main.py :main.py). The board
# then appears on the computer as a USB serial port and answers one line per request:
#
#   I                 -> "I <dies> <id die0> ... <frame bits> <info>"    board and die check
#   T <token> <pos>   -> "R <token> <best logit> <cycles die0> ..."      run one token through every die
#   X                 -> "X"                                             reset the dies
#
# Pins (hardwire/board/design.py): GPIO2 SCK, GPIO3 MOSI, GPIO4 MISO, GPIO5 die reset (active low),
# GPIO6+k chip select of die k, GPIO14+k done interrupt of die k, GPIO25 LED.
# Big boards (board_config.CS == "595", up to 64 dies): the chip selects come from a chain of
# 74HC595 shift registers (GPIO6 data, GPIO7 shift clock, GPIO8 latch) and only the last die's
# done interrupt is wired (board_config.IRQ_PIN). `hardwire board` writes board_config.py.
# The dies' SPI port samples SCK with their own clock: keep SCK at most 1/10 of the die clock.
import sys

try:
    import machine
    import select
    MICRO = True
except ImportError:          # imported by the host-side tests with stand-in pins and SPI
    MICRO = False

ID = 0x48570001
CS_BASE, IRQ_BASE, MAX_DIES = 6, 14, 8      # direct chip selects; 595 boards take up to 64
R_ID, R_CTRL, R_TOKEN, R_POS, R_STATUS, R_TOKOUT, R_BESTLO, R_BESTHI, R_CYCLES, R_INFO, R_FRAME, R_CLK = range(12)
# R_CLK: bits 7..0 PLL multiplier, 8 enable, 9 core on the PLL; reads back 16 lock, 17 present, 18 on the PLL
START, AUTOSTART, TXAUTO = 1, 2, 4


class Board:
    def __init__(self, spi, cs, irq, rst, led=None):
        self.spi, self.cs, self.irq, self.rst, self.led = spi, cs, irq, rst, led
        self.n = 0

    def wr(self, k, addr, v):
        self.cs[k].value(0)
        self.spi.write(bytes([0x01, addr, (v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255, v & 255]))
        self.cs[k].value(1)

    def rd(self, k, addr):
        self.cs[k].value(0)
        self.spi.write(bytes([0x02, addr]))
        b = self.spi.read(4, 0)
        self.cs[k].value(1)
        return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]

    def reset(self):
        self.rst.value(0)
        for _ in range(1000):
            pass
        self.rst.value(1)
        # count the dies that answer with the right ID; configure the chain
        self.n = 0
        for k in range(min(len(self.cs), getattr(Board, "MAX", MAX_DIES))):
            if self.rd(k, R_ID) != ID:
                break
            self.n = k + 1
        for k in range(self.n):
            self.wr(k, R_CTRL, (AUTOSTART if k > 0 else 0) | (TXAUTO if k < self.n - 1 else 0))
        # dies with a PLL boot on the reference clock: set the multiplier, wait for lock, switch over
        m = getattr(Board, "PLL_MULT", 0)
        self.on_pll = 0
        for k in range(self.n if m else 0):
            self.wr(k, R_CLK, m | 0x100)
            v = 0
            for _ in range(1000):
                v = self.rd(k, R_CLK)
                if v & (1 << 16) or not v & (1 << 17):
                    break
            if not v & (1 << 17) or not v & (1 << 16):
                continue                         # no PLL on this die, or it did not lock: stay on the reference
            self.wr(k, R_CLK, m | 0x300)
            if self.rd(k, R_CLK) & (1 << 18):
                self.on_pll += 1
        return self.n

    def token(self, tok, pos):
        n = self.n
        last = n - 1
        self.wr(last, R_CTRL, AUTOSTART if n > 1 else 0)          # clear the last die's done flag
        self.wr(0, R_TOKEN, tok)
        self.wr(0, R_POS, pos)
        if self.led:
            self.led.value(1)
        self.wr(0, R_CTRL, START | (TXAUTO if n > 1 else 0))     # the link starts the other dies
        while not self.irq[last].value():
            pass
        if self.led:
            self.led.value(0)
        out = self.rd(last, R_TOKOUT)
        lo, hi = self.rd(last, R_BESTLO), self.rd(last, R_BESTHI)
        best = ((hi & 0xFFFF) << 32) | lo
        if best >> 47:
            best -= 1 << 48
        cycles = [self.rd(k, R_CYCLES) for k in range(n)]
        return out, best, cycles

    def info(self):
        ids = [self.rd(k, R_ID) for k in range(self.n)]
        return ids, self.rd(0, R_FRAME) if self.n else 0, self.rd(0, R_INFO) if self.n else 0

    def handle(self, line):
        f = line.split()
        if not f:
            return None
        if f[0] == "T" and len(f) == 3:
            tok, best, cyc = self.token(int(f[1]), int(f[2]))
            return "R %d %d %s" % (tok, best, " ".join(str(c) for c in cyc))
        if f[0] == "I":
            ids, frame, info = self.info()
            return "I %d %s %d %d" % (self.n, " ".join("%08x" % i for i in ids), frame, info)
        if f[0] == "X":
            self.reset()
            return "X %d" % self.n
        return "E unknown request"


class ShiftSelect:
    """chip selects through 74HC595 registers: die k on output k % 8 of register k // 8"""

    def __init__(self, ser, srclk, rclk, n):
        self.ser, self.srclk, self.rclk, self.n = ser, srclk, rclk, n
        self.bits = [1] * n
        self._push()

    def _push(self):
        m = -(-self.n // 8) * 8
        for k in range(m - 1, -1, -1):          # the first bit shifted ends up on the last register's QH
            self.ser.value(self.bits[k] if k < self.n else 1)
            self.srclk.value(1)
            self.srclk.value(0)
        self.rclk.value(1)
        self.rclk.value(0)

    def pin(self, k):
        sel = self

        class _P:
            def value(self, v=None):
                if v is not None and k < sel.n and sel.bits[k] != v:
                    sel.bits[k] = v
                    sel._push()
        return _P()


def main():
    spi = machine.SPI(0, baudrate=2_000_000, polarity=0, phase=0, bits=8, firstbit=machine.SPI.MSB,
                      sck=machine.Pin(2), mosi=machine.Pin(3), miso=machine.Pin(4))
    try:
        import board_config as cfg
    except ImportError:
        cfg = None
    if cfg is not None and cfg.CS == "595":
        Board.MAX = cfg.DIES
        Board.PLL_MULT = getattr(cfg, "PLL_MULT", 0)
        P = machine.Pin
        sh = ShiftSelect(P(6, P.OUT), P(7, P.OUT, value=0), P(8, P.OUT, value=0), cfg.DIES)
        cs = [sh.pin(k) for k in range(cfg.DIES)]
        last = P(cfg.IRQ_PIN, P.IN, P.PULL_DOWN)
        irq = [last] * cfg.DIES                    # only the last die's interrupt is wired
    else:
        cs = [machine.Pin(CS_BASE + k, machine.Pin.OUT, value=1) for k in range(MAX_DIES)]
        irq = [machine.Pin(IRQ_BASE + k, machine.Pin.IN, machine.Pin.PULL_DOWN) for k in range(MAX_DIES)]
    rst = machine.Pin(5, machine.Pin.OUT, value=0)
    led = machine.Pin(25, machine.Pin.OUT, value=0)
    b = Board(spi, cs, irq, rst, led)
    b.reset()
    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)
    buf = ""
    while True:
        if poll.poll(100):
            c = sys.stdin.read(1)
            if c in "\r\n":
                r = b.handle(buf)
                buf = ""
                if r:
                    sys.stdout.write(r + "\n")
            else:
                buf += c


if MICRO and __name__ == "__main__":
    main()
