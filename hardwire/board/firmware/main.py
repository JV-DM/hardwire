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
# The dies' SPI port samples SCK with their own clock: keep SCK at most 1/10 of the die clock.
import sys

try:
    import machine
    import select
    MICRO = True
except ImportError:          # imported by the host-side tests with stand-in pins and SPI
    MICRO = False

ID = 0x48570001
CS_BASE, IRQ_BASE, MAX_DIES = 6, 14, 8
R_ID, R_CTRL, R_TOKEN, R_POS, R_STATUS, R_TOKOUT, R_BESTLO, R_BESTHI, R_CYCLES, R_INFO, R_FRAME = range(11)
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
        for k in range(MAX_DIES):
            if self.rd(k, R_ID) != ID:
                break
            self.n = k + 1
        for k in range(self.n):
            self.wr(k, R_CTRL, (AUTOSTART if k > 0 else 0) | (TXAUTO if k < self.n - 1 else 0))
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


def main():
    spi = machine.SPI(0, baudrate=2_000_000, polarity=0, phase=0, bits=8, firstbit=machine.SPI.MSB,
                      sck=machine.Pin(2), mosi=machine.Pin(3), miso=machine.Pin(4))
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
