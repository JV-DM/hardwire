"""What a real die needs around the engine: a host port, a chip-to-chip link, memories that exist
as silicon macros, and a pad ring.

    llm_soc   = llm_chip (engine + memories) + SPI target + link transmitter/receiver + registers
    chip_top  = llm_soc + IHP SG13G2 I/O cells (the module the full-chip layout flow builds)

Host port (SPI mode 0, MSB first; SCK at most clk/10: it is oversampled in the core clock domain):

    write: 0x01, addr, d31..d24, d23..d16, d15..d8, d7..d0
    read : 0x02, addr, then 4 bytes clocked out on MISO (MISO is driven only while CS_N is low)

    addr  register
    0x00  ID       0x48570001 ("HW", version 1)
    0x01  CTRL     bit0 start (write 1: run one token), bit1 autostart (start when a link frame
                   arrives), bit2 txauto (send a link frame when the token is done); any write
                   clears the done flag
    0x02  TOKEN    input token          0x03  POS     position
    0x04  STATUS   bit0 busy, bit1 done (cleared by the next start; also drives IRQ), bit2 frame
                   received, bit3 transmitting
    0x05  TOK_OUT  best token so far    0x06/0x07  best logit bits 31..0 / 47..32 (sign-extended)
    0x08  CYCLES   clock cycles of the last token
    0x09  INFO     lanes << 24 | model dim      0x0A  FRAME  link frame length in bits
    0x0B  CLK      write: bits 7..0 PLL multiplier, bit8 PLL enable, bit9 run the core from the PLL
                   read:  the same, plus bit16 PLL locked, bit17 PLL present, bit18 core on the PLL
    0x0C  ECC      bits 15..0 weight-ROM reads corrected by ECC (saturating), bit16 a read had two
                   bad bits in one code word (uncorrectable); any write clears both

Clock: the die boots on its reference clock pin (the board's 100 MHz oscillator). A die built with
a PLL (pll=True) has the core clock come from llm_clkgen: the host programs the multiplier, enables
the PLL, waits for lock and then moves the core over with a glitch-free switch (no short pulses;
every register keeps its value). The PLL itself is the foundry's macro (module llm_pll, a
behavioural model for simulation); the switch only goes over while the PLL reports lock. Without a
PLL the core runs straight from the pin and CLK reads "not present".

Link (daisy chain, die k TX -> die k+1 RX): LANES data wires, a valid wire and a strobe that
toggles once per LANES-bit beat; a beat takes 4 core clocks (data, strobe, hold, hold), so the
receiver can sample with plain two-flop synchronizers when both dies run from the same
reference clock (any phase). A frame carries, least significant beat first:
    {pos, token in, best token, best logit (48), x (DIM*XW), activation (DIM*AB)}
exactly the wires hardwire.llm.system connects between dies in simulation.

Memories: the KV cache and the attention score buffer are read asynchronously by the engine;
on silicon they are IHP single-port SRAM macros clocked on the falling edge (address settles in
the first half of the cycle, data is back before the next rising edge). Memories smaller than
FLOP_BITS stay flip-flops. The SiLU and RoPE tables become mask ROMs read the same way
(hardwire.rom.emit_tables).
"""
from __future__ import annotations

import glob
import math
import os
import re
from typing import Dict, List, Tuple

FLOP_BITS = 16384
ID = 0x48570001

# ------------------------------------------------------------------ SRAM macros
SRAM_RE = re.compile(r"RM_IHPSG13_1P_(\d+)x(\d+)_c\d_bm_bist")


def sram_catalog(platform_dir: str) -> List[Tuple[str, int, int, float, float]]:
    """(name, depth, width, w_um, h_um) of every IHP SRAM macro in the platform's LEF folder"""
    out = []
    for f in sorted(glob.glob(os.path.join(platform_dir, "lef", "RM_IHPSG13_1P_*.lef"))):
        name = os.path.basename(f)[:-4]
        m = SRAM_RE.fullmatch(name)
        if not m:
            continue
        size = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", open(f).read())
        out.append((name, int(m.group(1)), int(m.group(2)), float(size.group(1)), float(size.group(2))))
    return out


def pick_sram(depth: int, width: int, catalog) -> Tuple[str, int, int, int, int]:
    """smallest total macro area; returns (name, depth, width, tiles deep, tiles wide)"""
    best = None
    for name, d, w, x, y in catalog:
        nd, nw = -(-depth // d), -(-width // w)
        area = nd * nw * x * y
        if best is None or area < best[0]:
            best = (area, (name, d, w, nd, nw))
    return best[1]


def _clog2(n):
    return max(1, (int(n) - 1).bit_length())


def gen_mem(name: str, depth: int, width: int, slice_bits: int, catalog) -> Tuple[str, List[str]]:
    """a memory with the engine's semantics (asynchronous read, write on the rising edge of a
    slice of `slice_bits` bits chosen by `sl`). Returns (Verilog, SRAM macro names used)."""
    aw = _clog2(depth)
    ns = width // slice_bits
    slw = _clog2(ns)
    port = (f"module {name}(input wire clk, input wire [{aw - 1}:0] a, input wire we, "
            + (f"input wire [{slw - 1}:0] sl, " if ns > 1 else "")
            + f"input wire [{slice_bits - 1}:0] d, output wire [{width - 1}:0] q);\n")
    if depth * width < FLOP_BITS or not catalog:
        body = (f"  reg [{width - 1}:0] m [0:{depth - 1}];\n  assign q = m[a];\n"
                f"  always @(posedge clk) if (we) m[a][{'sl*' + str(slice_bits) if ns > 1 else '0'} +: {slice_bits}] <= d;\n")
        return port + body + "endmodule\n", []
    mn, md, mw, nd, nw = pick_sram(depth, width, catalog)
    maw = _clog2(md)
    W = nw * mw
    lines = [port,
             "  // falling-edge SRAM: reads like the engine's asynchronous memory model",
             "  wire clkn = ~clk;",
             f"  wire [{W - 1}:0] din = {{{-(-W // slice_bits)}{{d}}}};",
             f"  wire [{W - 1}:0] bm;",
             "  genvar s;"]
    if ns > 1:
        lines.append(f"  generate for (s = 0; s < {-(-W // slice_bits)}; s = s + 1) begin : bms\n"
                     f"    assign bm[s*{slice_bits} +: {slice_bits}] = {{{slice_bits}{{we && sl == s}}}};\n  end endgenerate")
    else:
        lines.append(f"  assign bm = {{{W}{{we}}}};")
    for i in range(nd):
        lines.append(f"  wire [{W - 1}:0] dout{i};")
        sel = f"(a[{aw - 1}:{maw}] == {i})" if nd > 1 else "1'b1"
        for j in range(nw):
            lines.append(
                f"  {mn} m{i}_{j} (.A_CLK(clkn), .A_MEN({sel}), .A_WEN(we), .A_REN(~we), "
                f".A_ADDR(a[{min(maw, aw) - 1}:0]), .A_DIN(din[{j * mw} +: {mw}]), .A_DOUT(dout{i}[{j * mw} +: {mw}]), "
                f".A_BM(bm[{j * mw} +: {mw}]), .A_DLY(1'b1), .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), "
                f".A_BIST_WEN(1'b0), .A_BIST_REN(1'b0), .A_BIST_ADDR({maw}'d0), .A_BIST_DIN({mw}'d0), .A_BIST_BM({mw}'d0));")
    if nd > 1:
        lines.append(f"  reg [{aw - maw - 1}:0] bsel;\n  always @(posedge clkn) if (!we) bsel <= a[{aw - 1}:{maw}];")
        mux = " :\n             ".join(f"(bsel == {i}) ? dout{i}[{width - 1}:0]" for i in range(nd - 1))
        lines.append(f"  assign q = {mux} : dout{nd - 1}[{width - 1}:0];")
    else:
        lines.append(f"  assign q = dout0[{width - 1}:0];")
    lines.append("endmodule\n")
    return "\n".join(lines), [mn] * (nd * nw)


def sram_sim_model(name: str, depth: int, width: int) -> str:
    """functional model of one IHP SRAM macro (the PDK's own model needs its behavioural library)"""
    aw = _clog2(depth)
    return f"""module {name}(input wire A_CLK, input wire A_MEN, input wire A_WEN, input wire A_REN,
  input wire [{aw - 1}:0] A_ADDR, input wire [{width - 1}:0] A_DIN, input wire A_DLY, output reg [{width - 1}:0] A_DOUT,
  input wire [{width - 1}:0] A_BM, input wire A_BIST_CLK, input wire A_BIST_EN, input wire A_BIST_MEN,
  input wire A_BIST_WEN, input wire A_BIST_REN, input wire [{aw - 1}:0] A_BIST_ADDR, input wire [{width - 1}:0] A_BIST_DIN,
  input wire [{width - 1}:0] A_BIST_BM);
  reg [{width - 1}:0] mem [0:{depth - 1}];
  always @(posedge A_CLK) if (A_MEN) begin
    if (A_WEN) mem[A_ADDR] <= (mem[A_ADDR] & ~A_BM) | (A_DIN & A_BM);
    else if (A_REN) A_DOUT <= mem[A_ADDR];
  end
endmodule
"""


def gen_memories(rep: Dict, catalog) -> Tuple[str, Dict[str, int], str]:
    """llm_kvmem + llm_scmem for one engine configuration; returns (Verilog, macro counts, sim models)"""
    kvw = rep["PPC"] * rep["KVD"] * rep["AB"]
    kv_v, kv_m = gen_mem("llm_kvmem", rep["KVG"], kvw, 8 * rep["AB"], catalog)
    scw = rep["AP"] * rep["PPC"] * 32
    sc_v, sc_m = gen_mem("llm_scmem", rep["SEQ"] // rep["PPC"], scw, scw, catalog)
    n_kv = 1 if rep.get("VFK", 0) else 2
    counts: Dict[str, int] = {}
    for m in kv_m * n_kv + sc_m:
        counts[m] = counts.get(m, 0) + 1
    sims = "".join(sram_sim_model(n, d, w) for n, d, w, *_ in catalog if n in counts)
    return kv_v + "\n" + sc_v, counts, sims


# ------------------------------------------------------------------ host port, link, registers
SOC = r"""
// ---------------------------------------------------------------- SPI target (mode 0, oversampled)
module llm_spi(input wire clk, input wire rst_n, input wire sck, input wire cs_n, input wire mosi,
               output reg miso, output wire miso_oe,
               output reg wr, output reg [7:0] addr, output reg [31:0] wdata, input wire [31:0] rdata);
  reg [2:0] s_sck, s_cs; reg [1:0] s_mosi;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin s_sck <= 0; s_cs <= 3'b111; s_mosi <= 0; end
    else begin s_sck <= {s_sck[1:0], sck}; s_cs <= {s_cs[1:0], cs_n}; s_mosi <= {s_mosi[0], mosi}; end
  wire rise = s_sck[1] & ~s_sck[2], fall = ~s_sck[1] & s_sck[2], sel = ~s_cs[1];
  assign miso_oe = ~cs_n;
  reg [5:0] nb; reg [7:0] sh, cmd; reg [31:0] so; reg load;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin nb <= 0; sh <= 0; cmd <= 0; so <= 0; load <= 0; wr <= 0; addr <= 0; wdata <= 0; miso <= 0; end
    else begin
      wr <= 0;
      load <= 0;
      if (load) so <= rdata;
      if (!sel) begin nb <= 0; end
      else begin
        if (rise) begin
          sh <= {sh[6:0], s_mosi[1]};
          nb <= (nb == 6'd63) ? nb : nb + 1;
          if (nb == 7) cmd <= {sh[6:0], s_mosi[1]};
          if (nb == 15) begin addr <= {sh[6:0], s_mosi[1]}; load <= 1; end
          if (nb >= 16 && nb < 48) wdata <= {wdata[30:0], s_mosi[1]};
          if (nb == 47 && cmd == 8'h01) wr <= 1;
        end
        if (fall && nb >= 16 && cmd == 8'h02) begin miso <= so[31]; so <= {so[30:0], 1'b0}; end
      end
    end
  end
endmodule

// ---------------------------------------------------------------- link transmitter: LANES bits per 4-clock beat
module llm_link_tx #(parameter FB = 8, parameter L = 4)(input wire clk, input wire rst_n, input wire go,
    input wire [FB-1:0] frame, output reg strobe, output reg valid, output reg [L-1:0] d, output wire busy);
  localparam NB = (FB + L - 1) / L;
  reg [NB*L-1:0] sh; reg [15:0] beat; reg [1:0] ph;
  assign busy = valid;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin sh <= 0; beat <= 0; ph <= 0; strobe <= 0; valid <= 0; d <= 0; end
    else if (!valid) begin
      if (go) begin sh <= {{(NB*L-FB){1'b0}}, frame}; beat <= 0; ph <= 0; valid <= 1; end
    end else begin
      ph <= ph + 1;
      case (ph)
        2'd0: d <= sh[L-1:0];
        2'd1: strobe <= ~strobe;
        2'd3: begin
          sh <= sh >> L;
          beat <= beat + 1;
          if (beat == NB - 1) valid <= 0;
        end
        default: ;
      endcase
    end
  end
endmodule

// ---------------------------------------------------------------- link receiver
module llm_link_rx #(parameter FB = 8, parameter L = 4)(input wire clk, input wire rst_n,
    input wire strobe, input wire valid, input wire [L-1:0] d, output reg [FB-1:0] frame, output reg got);
  localparam NB = (FB + L - 1) / L;
  reg [2:0] s_st, s_v; reg [L-1:0] s_d0, s_d1;
  reg [NB*L-1:0] sh; reg [15:0] beat;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin s_st <= 0; s_v <= 0; s_d0 <= 0; s_d1 <= 0; sh <= 0; beat <= 0; frame <= 0; got <= 0; end
    else begin
      s_st <= {s_st[1:0], strobe}; s_v <= {s_v[1:0], valid}; s_d0 <= d; s_d1 <= s_d0;
      got <= 0;
      if (!s_v[1]) beat <= 0;
      else if (s_st[1] != s_st[2]) begin
        sh <= {s_d1, sh[NB*L-1:L]};
        beat <= beat + 1;
        if (beat == NB - 1) begin frame <= {s_d1, sh[NB*L-1:L]}; got <= 1; end   // padding beats sit above FB
      end
    end
  end
endmodule


// ---------------------------------------------------------------- fast link: one L-bit beat per clock
// The sender forwards its clock inverted (tx_strobe = ~clk): data launched on the sender's rising
// edge is captured by the receiver on the forwarded edge in the middle of the data eye. An 8-entry
// asynchronous FIFO (Gray-coded pointers) carries the beats into the receiver's own clock, so the
// dies need the same frequency (within the FIFO's slack), not the same phase.
module llm_link_tx_fast #(parameter FB = 8, parameter L = 4)(input wire clk, input wire rst_n, input wire go,
    input wire [FB-1:0] frame, output wire strobe, output reg valid, output reg [L-1:0] d, output wire busy);
  localparam NB = (FB + L - 1) / L;
  reg [NB*L-1:0] sh; reg [15:0] beat;
  assign strobe = ~clk;
  assign busy = valid;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin sh <= 0; beat <= 0; valid <= 0; d <= 0; end
    else if (!valid) begin
      if (go) begin
        d <= frame[L-1:0];
        sh <= {{(NB*L-FB){1'b0}}, frame} >> L;
        beat <= 1; valid <= 1;
      end
    end else if (beat == NB) begin
      valid <= 0;
    end else begin
      d <= sh[L-1:0]; sh <= sh >> L; beat <= beat + 1;
    end
  end
endmodule

module llm_link_rx_fast #(parameter FB = 8, parameter L = 4)(input wire clk, input wire rst_n,
    input wire strobe, input wire valid, input wire [L-1:0] d, output reg [FB-1:0] frame, output reg got);
  localparam NB = (FB + L - 1) / L;
  // ---- forwarded-clock side: capture, mark the first beat of a frame, push
  reg [L:0] mem [0:7];
  reg [3:0] wb, wg; reg vprev;
  always @(posedge strobe or negedge rst_n) begin
    if (!rst_n) begin wb <= 0; wg <= 0; vprev <= 0; end
    else begin
      vprev <= valid;
      if (valid) begin
        mem[wb[2:0]] <= {valid & ~vprev, d};
        wb <= wb + 1; wg <= (wb + 1) ^ ((wb + 1) >> 1);
      end
    end
  end
  // ---- core-clock side: pop one beat per clock, assemble the frame
  reg [3:0] wg1, wg2, rb; reg [NB*L-1:0] sh; reg [15:0] beat;
  wire [3:0] rg = rb ^ (rb >> 1);
  wire [L:0] q = mem[rb[2:0]];
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin wg1 <= 0; wg2 <= 0; rb <= 0; sh <= 0; beat <= 0; frame <= 0; got <= 0; end
    else begin
      wg1 <= wg; wg2 <= wg1;
      got <= 0;
      if (rg != wg2) begin
        rb <= rb + 1;
        if (q[L] || beat == 0) begin
          sh <= {q[L-1:0], sh[NB*L-1:L]}; beat <= 1;
          if (NB == 1) begin frame <= {q[L-1:0], sh[NB*L-1:L]}; got <= 1; beat <= 0; end
        end else begin
          sh <= {q[L-1:0], sh[NB*L-1:L]};
          if (beat == NB - 1) begin frame <= {q[L-1:0], sh[NB*L-1:L]}; got <= 1; beat <= 0; end
          else beat <= beat + 1;
        end
      end
    end
  end
endmodule

// ---------------------------------------------------------------- engine + host port + link
module llm_soc #(parameter MEMDIR = "./")(
  input wire clk, input wire rst_n,
  input wire sck, input wire cs_n, input wire mosi, output wire miso, output wire miso_oe, output wire irq,
  input wire rx_strobe, input wire rx_valid, input wire [@LANES@-1:0] rx_d,
  output wire tx_strobe, output wire tx_valid, output wire [@LANES@-1:0] tx_d,
  output reg [9:0] clkcfg, input wire [2:0] clkstat
);
  localparam FB = @POSW@ + 2*@TOKW@ + 48 + @DIM@*@XW@ + @DIM@*@AB@;
  wire wr; wire [7:0] addr; wire [31:0] wdata; reg [31:0] rdata;
  llm_spi spi(.clk(clk), .rst_n(rst_n), .sck(sck), .cs_n(cs_n), .mosi(mosi), .miso(miso), .miso_oe(miso_oe),
              .wr(wr), .addr(addr), .wdata(wdata), .rdata(rdata));
  reg [@TOKW@-1:0] tok_r; reg [@POSW@-1:0] pos_r; reg autostart, txauto, done_f, start_r;
  reg [@DIM@*@XW@-1:0] x_r; reg [@DIM@*@AB@-1:0] a_r; reg signed [47:0] best_r; reg [@TOKW@-1:0] besti_r;
  reg rx_full; reg [31:0] cyc, cyc_last;
  wire done, busy; wire [@TOKW@-1:0] tok_out; wire signed [47:0] best_logit;
  wire rom_ce, rom_ue; reg [15:0] ecc_n; reg ecc_bad;
  wire [@DIM@*@XW@-1:0] x_out; wire [@DIM@*@AB@-1:0] a_out;
  llm_chip #(.MEMDIR(MEMDIR)) chip(.clk(clk), .rst_n(rst_n), .start(start_r), .tok_in(tok_r), .pos_in(pos_r),
    .done(done), .tok_out(tok_out), .best_logit(best_logit), .busy(busy),
    .x_in(x_r), .x_out(x_out), .a_in(a_r), .a_out(a_out), .best_in(best_r), .besti_in(besti_r),
    .rom_ce(rom_ce), .rom_ue(rom_ue));
  wire [FB-1:0] rx_frame; wire rx_got, tx_busy;
  reg tx_go;
  @LINKRX@ #(.FB(FB), .L(@LANES@)) rx(.clk(clk), .rst_n(rst_n), .strobe(rx_strobe), .valid(rx_valid), .d(rx_d),
    .frame(rx_frame), .got(rx_got));
  @LINKTX@ #(.FB(FB), .L(@LANES@)) tx(.clk(clk), .rst_n(rst_n), .go(tx_go),
    .frame({pos_r, tok_r, tok_out, best_logit, x_out, a_out}), .strobe(tx_strobe), .valid(tx_valid), .d(tx_d), .busy(tx_busy));
  assign irq = done_f;
  always @* begin
    case (addr)
      8'h00: rdata = 32'h@ID@;
      8'h01: rdata = {29'd0, txauto, autostart, 1'b0};
      8'h02: rdata = tok_r;
      8'h03: rdata = pos_r;
      8'h04: rdata = {28'd0, tx_busy, rx_full, done_f, busy};
      8'h05: rdata = tok_out;
      8'h06: rdata = best_logit[31:0];
      8'h07: rdata = {{16{best_logit[47]}}, best_logit[47:32]};
      8'h08: rdata = cyc_last;
      8'h09: rdata = {8'd@LANES@, 8'd@FAST@, 16'd@DIM@};
      8'h0A: rdata = FB;
      8'h0B: rdata = {13'd0, clkstat, 6'd0, clkcfg};
      8'h0C: rdata = {15'd0, ecc_bad, ecc_n};
      default: rdata = 32'd0;
    endcase
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      tok_r <= 0; pos_r <= 0; autostart <= 0; txauto <= 0; done_f <= 0; start_r <= 0; tx_go <= 0;
      x_r <= 0; a_r <= 0; best_r <= 0; besti_r <= 0; rx_full <= 0; cyc <= 0; cyc_last <= 0; clkcfg <= 0;
      ecc_n <= 0; ecc_bad <= 0;
    end else begin
      start_r <= 0;
      tx_go <= 0;
      if (busy) cyc <= cyc + 1;
      if (busy && rom_ce && ecc_n != 16'hFFFF) ecc_n <= ecc_n + 1;
      if (busy && rom_ue) ecc_bad <= 1;
      if (wr) case (addr)
        8'h01: begin autostart <= wdata[1]; txauto <= wdata[2]; done_f <= 0;
                     if (wdata[0]) begin start_r <= 1; done_f <= 0; cyc <= 0; end end
        8'h02: tok_r <= wdata[@TOKW@-1:0];
        8'h03: pos_r <= wdata[@POSW@-1:0];
        8'h0B: clkcfg <= wdata[9:0];
        8'h0C: begin ecc_n <= 0; ecc_bad <= 0; end
        default: ;
      endcase
      if (rx_got) begin
        {pos_r, tok_r, besti_r, best_r, x_r, a_r} <= rx_frame;
        rx_full <= 1;
        if (autostart) begin start_r <= 1; done_f <= 0; cyc <= 0; end
      end
      if (start_r) rx_full <= 0;
      if (done && !done_f && !start_r) begin
        done_f <= 1;
        cyc_last <= cyc + 1;
        if (txauto) tx_go <= 1;
      end
    end
  end
endmodule
"""


def frame_bits(rep: Dict) -> int:
    return rep["POSW"] + 2 * rep["TOKW"] + 48 + rep["DIM"] * rep["XW"] + rep["DIM"] * rep["AB"]


def gen_soc(rep: Dict, lanes: int = 4, fast: bool = False) -> str:
    """fast=False: beats of 4 core clocks sampled through synchronizers (any phase, slow);
    fast=True: one beat per clock with a forwarded clock and an asynchronous FIFO"""
    s = SOC
    for k, v in dict(LANES=lanes, POSW=rep["POSW"], TOKW=rep["TOKW"], DIM=rep["DIM"], XW=rep["XW"],
                     AB=rep["AB"], ID=f"{ID:08x}", FAST=int(fast),
                     LINKRX="llm_link_rx_fast" if fast else "llm_link_rx",
                     LINKTX="llm_link_tx_fast" if fast else "llm_link_tx").items():
        s = s.replace(f"@{k}@", str(v))
    return s


CLKGEN_PLL = """
// ---------------------------------------------------------------- clock: PLL + glitch-free switch
module llm_clkgen(input wire ref_clk, input wire rst_n, input wire [9:0] cfg, output wire core_clk,
                  output wire [2:0] stat);
  wire pll_clk, lock;
  llm_pll pll(.ref_clk(ref_clk), .en(cfg[8]), .mult(cfg[7:0]), .clk_out(pll_clk), .lock(lock));
  // lock seen from the reference domain: the switch only goes over to a locked PLL
  reg l0, l1;
  always @(posedge ref_clk or negedge rst_n) if (!rst_n) {l1, l0} <= 2'b00; else {l1, l0} <= {l0, lock};
  wire sel = cfg[9] & l1;
  // classic two-flop-per-side switch: one side lets go (on its falling edge) before the other takes over
  reg q0a, q0b, q1a, q1b;
  always @(posedge ref_clk or negedge rst_n) if (!rst_n) q0a <= 1'b1; else q0a <= ~sel & ~q1b;
  always @(negedge ref_clk or negedge rst_n) if (!rst_n) q0b <= 1'b1; else q0b <= q0a;
  always @(posedge pll_clk or negedge rst_n) if (!rst_n) q1a <= 1'b0; else q1a <= sel & ~q0b;
  always @(negedge pll_clk or negedge rst_n) if (!rst_n) q1b <= 1'b0; else q1b <= q1a;
  assign core_clk = (ref_clk & q0b) | (pll_clk & q1b);
  assign stat = {q1b, 1'b1, l1};
endmodule
"""

CLKGEN_NONE = """
// ---------------------------------------------------------------- clock: straight from the pin (no PLL)
module llm_clkgen(input wire ref_clk, input wire rst_n, input wire [9:0] cfg, output wire core_clk,
                  output wire [2:0] stat);
  assign core_clk = ref_clk;
  assign stat = 3'b000;
endmodule
"""

PLL_MODEL = """
// behavioural model of the foundry PLL macro (simulation only): measures the reference period,
// runs at reference x mult, reports lock after 16 reference cycles
module llm_pll(input wire ref_clk, input wire en, input wire [7:0] mult, output reg clk_out, output reg lock);
  realtime t_last, period;
  integer cnt;
  initial begin clk_out = 1'b0; lock = 1'b0; t_last = 0; period = 0; cnt = 0; end
  always @(posedge ref_clk) begin
    if (!en) begin lock <= 1'b0; cnt = 0; end
    else begin
      if (t_last > 0) period = $realtime - t_last;
      t_last = $realtime;
      if (cnt < 16) cnt = cnt + 1;
      lock <= (cnt >= 16);
    end
  end
  always begin
    if (en && period > 0 && mult != 0) begin
      #(period / (2.0 * mult)) clk_out = ~clk_out;
    end else begin
      clk_out = 1'b0;
      @(posedge ref_clk);
    end
  end
endmodule
"""


# ------------------------------------------------------------------ pad ring
def pad_list(lanes: int = 4) -> List[Tuple[str, str, str]]:
    """(pad instance, cell, signal) in ring order: west (bottom->top), north (left->right),
    east (bottom->top), south (left->right) - the order OpenROAD's place_pads takes per row.
    Every side gets one core and one I/O supply pair."""
    sig_in = [("clk", "sg13g2_IOPadIn"), ("rst_n", "sg13g2_IOPadIn"), ("sck", "sg13g2_IOPadIn"),
              ("cs_n", "sg13g2_IOPadIn"), ("mosi", "sg13g2_IOPadIn")]
    sig_host = [("miso", "sg13g2_IOPadTriOut4mA"), ("irq", "sg13g2_IOPadOut4mA")]
    sig_rx = [("rx_strobe", "sg13g2_IOPadIn"), ("rx_valid", "sg13g2_IOPadIn")] + \
             [(f"rx_d{i}", "sg13g2_IOPadIn") for i in range(lanes)]
    sig_tx = [("tx_strobe", "sg13g2_IOPadOut16mA"), ("tx_valid", "sg13g2_IOPadOut16mA")] + \
             [(f"tx_d{i}", "sg13g2_IOPadOut16mA") for i in range(lanes)]
    sides = {"west": sig_rx, "north": sig_in + sig_host, "east": sig_tx[::-1], "south": []}
    # balance: move host pins to the south side so every side has a similar count
    sides["south"] = sides["north"][4:]
    sides["north"] = sides["north"][:4]
    out = []
    for side in ("west", "north", "east", "south"):
        sig = sides[side]
        half = len(sig) // 2
        ring = sig[:half] + [("vdd", "sg13g2_IOPadVdd"), ("vss", "sg13g2_IOPadVss"),
                             ("iovdd", "sg13g2_IOPadIOVdd"), ("iovss", "sg13g2_IOPadIOVss")] + sig[half:]
        for name, cell in ring:
            inst = f"pad_{name}_{side}" if name in ("vdd", "vss", "iovdd", "iovss") else f"pad_{name}"
            out.append((side, inst, cell, name))
    return out


def gen_pads(rep: Dict, lanes: int = 4) -> str:
    pads = pad_list(lanes)
    sig = [p for p in pads if p[3] not in ("vdd", "vss", "iovdd", "iovss")]
    ports = ", ".join(("output wire " if ("Out" in p[2]) else "input wire ") + p[3] for p in sig)
    core = [f"  wire c_{p[3]};" for p in sig]
    inst = []
    for side, i, cell, name in pads:
        if name in ("vdd", "vss", "iovdd", "iovss"):
            inst.append(f"  {cell} {i} ();")
        elif cell == "sg13g2_IOPadIn":
            inst.append(f"  {cell} {i} (.pad({name}), .p2c(c_{name}));")
        elif cell.startswith("sg13g2_IOPadTriOut"):
            inst.append(f"  {cell} {i} (.pad({name}), .c2p(c_{name}), .c2p_en(c_miso_oe));")
        else:
            inst.append(f"  {cell} {i} (.pad({name}), .c2p(c_{name}));")
    rx = "{" + ", ".join(f"c_rx_d{i}" for i in reversed(range(lanes))) + "}"
    tx = "{" + ", ".join(f"c_tx_d{i}" for i in reversed(range(lanes))) + "}"
    return f"""
// ---------------------------------------------------------------- the die: core + IHP SG13G2 pad ring
module chip_top #(parameter MEMDIR = "./")({ports});
{chr(10).join(core)}
  wire c_miso_oe;
  wire core_clk; wire [9:0] clkcfg; wire [2:0] clkstat;
{chr(10).join(inst)}
  llm_clkgen clkgen(.ref_clk(c_clk), .rst_n(c_rst_n), .cfg(clkcfg), .core_clk(core_clk), .stat(clkstat));
  llm_soc #(.MEMDIR(MEMDIR)) soc(.clk(core_clk), .rst_n(c_rst_n), .sck(c_sck), .cs_n(c_cs_n), .mosi(c_mosi),
    .miso(c_miso), .miso_oe(c_miso_oe), .irq(c_irq), .rx_strobe(c_rx_strobe), .rx_valid(c_rx_valid), .rx_d({rx}),
    .tx_strobe(c_tx_strobe), .tx_valid(c_tx_valid), .tx_d({tx}), .clkcfg(clkcfg), .clkstat(clkstat));
endmodule
"""


IO_SIM = """
// functional models of the IHP SG13G2 I/O cells used by chip_top (simulation only)
module sg13g2_IOPadIn(input wire pad, output wire p2c); assign p2c = pad; endmodule
module sg13g2_IOPadOut4mA(output wire pad, input wire c2p); assign pad = c2p; endmodule
module sg13g2_IOPadOut16mA(output wire pad, input wire c2p); assign pad = c2p; endmodule
module sg13g2_IOPadTriOut4mA(output wire pad, input wire c2p, input wire c2p_en); assign pad = c2p_en ? c2p : 1'bz; endmodule
module sg13g2_IOPadVdd(); endmodule
module sg13g2_IOPadVss(); endmodule
module sg13g2_IOPadIOVdd(); endmodule
module sg13g2_IOPadIOVss(); endmodule
"""


def link_seconds(fb: int, lanes: int, fast: bool, f_hz: float, latency_ns: float = 20.0) -> float:
    """time for one frame to cross one link: beats (one per clock when fast, one per 4 clocks
    otherwise) plus synchronizer / FIFO latency and the wire"""
    beats = -(-fb // lanes)
    return beats * (1 if fast else 4) / f_hz + (4 / f_hz) + latency_ns * 1e-9


def write_top(out: str, im, lanes: int = 4, platform_dir: str = None, fast: bool = False, pll: bool = False) -> Dict:
    """write chip_top.v (soc + pads + memories) and sim_models.v next to engine.v; returns a summary"""
    from .engine_rtl import engine_params
    rep = engine_params(im.params)
    cat = sram_catalog(platform_dir) if platform_dir else []
    mem_v, macros, sims = gen_memories(rep, cat)
    open(os.path.join(out, "chip_top.v"), "w").write(
        "// generated by hardwire.llm.chiptop\n" + mem_v + gen_soc(rep, lanes, fast) +
        (CLKGEN_PLL if pll else CLKGEN_NONE) + gen_pads(rep, lanes))
    open(os.path.join(out, "sim_models.v"), "w").write(IO_SIM + sims + (PLL_MODEL if pll else ""))
    return dict(sram_macros=macros, frame_bits=frame_bits(rep), lanes=lanes, fast_link=fast, pads=pad_list(lanes),
                rep=rep, pll=pll)


# ------------------------------------------------------------------ board-level simulation
BOARD_TB = r"""
`timescale 1ns/1ps
module tb;
  reg clk = 0, rst_n = 0, sck = 0, mosi = 0;
  reg [@N@-1:0] cs_n = {@N@{1'b1}};
  wire miso;
  wire [@N@-1:0] irq;
  wire [@N@:0] st, vl;
  wire [@L@-1:0] dl [0:@N@];
  assign st[0] = 1'b0; assign vl[0] = 1'b0; assign dl[0] = 0;
  always #5 clk = ~clk;
@DIES@
  // ---- SPI master: the same transactions the board's firmware issues
  localparam HALF = 50;     // SCK = clk/10
  task xfer(input integer k, input [7:0] b, output [7:0] r);
    integer i;
    begin
      for (i = 7; i >= 0; i = i - 1) begin
        mosi = b[i]; #(HALF); sck = 1; r = {r[6:0], miso}; #(HALF); sck = 0;
      end
    end
  endtask
  task wr(input integer k, input [7:0] a, input [31:0] v);
    reg [7:0] r;
    begin
      cs_n[k] = 0; #(HALF);
      xfer(k, 8'h01, r); xfer(k, a, r); xfer(k, v[31:24], r); xfer(k, v[23:16], r); xfer(k, v[15:8], r); xfer(k, v[7:0], r);
      #(HALF); cs_n[k] = 1; #(4*HALF);
    end
  endtask
  task rd(input integer k, input [7:0] a, output [31:0] v);
    reg [7:0] r;
    begin
      cs_n[k] = 0; #(HALF);
      xfer(k, 8'h02, r); xfer(k, a, r);
      xfer(k, 8'h00, r); v[31:24] = r; xfer(k, 8'h00, r); v[23:16] = r;
      xfer(k, 8'h00, r); v[15:8] = r;  xfer(k, 8'h00, r); v[7:0] = r;
      #(HALF); cs_n[k] = 1; #(4*HALF);
    end
  endtask
  reg [@TOKW@-1:0] prompt [0:@PLEN@-1];
  integer pos, f, k;
  reg [31:0] v, lo, hi, cur;
  initial begin
    $readmemh("prompt.hex", prompt);
    f = $fopen("board_out.txt", "w");
    #100 rst_n = 1; #100;
    for (k = 0; k < @N@; k = k + 1) begin
      rd(k, 8'h00, v);
      if (v != 32'h@ID@) begin $display("BAD ID die %0d: %h", k, v); $finish; end
      wr(k, 8'h01, ((k > 0) ? 2 : 0) | ((k < @N@ - 1) ? 4 : 0));
      if (@MULT@ > 0) begin                               // PLL bring-up, as the firmware does it
        wr(k, 8'h0B, @MULT@ | 32'h100);
        rd(k, 8'h0B, v);
        while (!v[16]) rd(k, 8'h0B, v);
        if (!v[17]) begin $display("die %0d has no PLL", k); $finish; end
        wr(k, 8'h0B, @MULT@ | 32'h300);
        rd(k, 8'h0B, v);
        if (!v[18]) begin $display("die %0d did not switch to its PLL: %h", k, v); $finish; end
        $display("die %0d on its PLL, x%0d", k, @MULT@);
      end
    end
    cur = prompt[0];
    for (pos = 0; pos < @STEPS@; pos = pos + 1) begin
      wr(@N@ - 1, 8'h01, (@N@ > 1) ? 2 : 0);            // clear the last die's done flag
      wr(0, 8'h02, cur); wr(0, 8'h03, pos);
      wr(0, 8'h01, 1 | ((@N@ > 1) ? 4 : 0));            // start die 0; the link starts the others
      wait (irq[@N@ - 1] == 1'b1);
      $fwrite(f, "%0d", pos);
      for (k = 0; k < @N@; k = k + 1) begin rd(k, 8'h08, v); $fwrite(f, " %0d", v); end
      rd(@N@ - 1, 8'h05, v); rd(@N@ - 1, 8'h06, lo); rd(@N@ - 1, 8'h07, hi);
      $fwrite(f, " %0d %0d\n", v, $signed({hi[15:0], lo}));
      $fflush(f);
      if (pos < @PLEN@ - 1) cur = prompt[pos + 1];
      else begin
        cur = v;
        if (v == @STOP@) pos = @STEPS@;
      end
    end
    for (k = 0; k < @N@; k = k + 1) begin rd(k, 8'h0C, v); $fwrite(f, "E %0d %0d\n", k, v); end
    $fclose(f);
    $display("SIM DONE");
    $finish;
  end
endmodule
"""


def _die_inst(k, n, lanes, memdir):
    rx = (f".rx_strobe(st[{k}]), .rx_valid(vl[{k}]), " +
          ", ".join(f".rx_d{i}(dl[{k}][{i}])" for i in range(lanes)))
    tx = (f".tx_strobe(st[{k + 1}]), .tx_valid(vl[{k + 1}]), " +
          ", ".join(f".tx_d{i}(dl[{k + 1}][{i}])" for i in range(lanes)))
    return (f"  d{k}_chip_top #(.MEMDIR(\"{memdir}\")) die{k} (.clk(dclk[{k}]), .rst_n(rst_n), .sck(sck), .cs_n(cs_n[{k}]), "
            f".mosi(mosi), .miso(miso), .irq(irq[{k}]), {rx}, {tx});")


def prefix_modules(text: str, prefix: str) -> str:
    """give every module defined in `text` (and every use of it) the prefix, so several dies with
    different ROM contents can be simulated together"""
    names = sorted(set(re.findall(r"^\s*module\s+(\w+)", text, re.M)), key=len, reverse=True)
    if not names:
        return text
    pat = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")
    return pat.sub(lambda m: f"{prefix}_{m.group(1)}", text)


def prepare_die(d: str, im, lanes: int = 4, platform_dir: str = None, mask_rom: bool = False,
                fast: bool = False, pll: bool = False, rom_ecc: bool = False, rom_faults: int = 0, seed: int = 1) -> Dict:
    """write everything one die needs next to its images in folder d: engine, chip top, ROM banks"""
    from .engine_rtl import gen_engine
    from ..rom.emit import emit, emit_tables
    open(os.path.join(d, "llm_engine.v"), "w").write(gen_engine(im.params))
    info = write_top(d, im, lanes, platform_dir, fast, pll)
    files = ["llm_engine.v", "chip_top.v"]
    if mask_rom:
        flips = {}
        if rom_faults:
            # manufacturing defects: single bits of the stored weight ROM inverted, each in its own word
            import random
            from ..rom.bank import ecc_width
            rng = random.Random(seed)
            P = im.params
            wb = P["R"] * 8 * P["WBL"]
            sw = ecc_width(wb) if rom_ecc else wb
            words = rng.sample(range(len(im.wrom)), min(rom_faults, len(im.wrom)))
            flips["llm_wrom"] = [(rng.randrange(P["NB"]), w, rng.randrange(sw)) for w in words]
        e = emit(im, os.path.join(d, "rom"), gds=False, ecc=rom_ecc, flips=flips)
        t = emit_tables(im, os.path.join(d, "rom"), gds=False)
        files += [os.path.relpath(f, d) for f in e["files"] + t["files"]]
    info["files"] = files
    return info


def simulate_board(out: str, ims, die_dirs, prompt, steps, stop=1, lanes=4, platform_dir=None,
                   mask_rom=False, timeout=6 * 3600, fast=False, phase_ns=0.0, pll_mult=0, rom_ecc=False,
                   rom_faults=0):
    """N dies of chip_top (pads included) on one board: daisy-chained links, one SPI bus with a chip
    select per die, driven by the transactions the board firmware uses. Returns rows of
    dict(pos, cycles per die, tok, best).
    pll_mult > 0: the dies get a PLL; the host boots them on the reference clock, sets the
    multiplier, waits for lock and moves every core onto its PLL before the first token.
    rom_ecc / rom_faults (mask_rom only): weight ROMs with ECC, and that many single-bit defects
    put into each die's weight ROM; the ECC register of every die is read at the end
    (returned as rows[i]["ecc"] on the last row)."""
    import shutil
    import subprocess
    import time
    n = len(ims)
    srcs, defs = [], ["-DSRAM_MACROS"] if platform_dir else []
    if mask_rom:
        defs += ["-DMASK_ROM", "-DMASK_ROM_TABLES"]
    sims = set()
    for k, (im, d) in enumerate(zip(ims, die_dirs)):
        info = prepare_die(d, im, lanes, platform_dir, mask_rom, fast, pll=pll_mult > 0, rom_ecc=rom_ecc,
                           rom_faults=rom_faults, seed=k + 1)
        text = "\n".join(open(os.path.join(d, f)).read() for f in info["files"])
        open(os.path.join(out, f"die{k}_all.v"), "w").write(prefix_modules(text, f"d{k}"))
        srcs.append(f"die{k}_all.v")
        sims.add(open(os.path.join(d, "sim_models.v")).read())
    open(os.path.join(out, "sim_models_all.v"), "w").write(_dedup_modules("\n".join(sims)))
    P0 = ims[0].params
    tokw = max(1, (P0["VOCAB"] - 1).bit_length())
    dies = [_die_inst(k, n, lanes, os.path.relpath(die_dirs[k], out) + "/") for k in range(n)]
    # every die runs on its own copy of the clock, shifted by k * phase_ns (board skew, own PLLs)
    clocks = [f"  wire [{n - 1}:0] dclk;"] + [
        f"  assign #({k * phase_ns:.3f}) dclk[{k}] = clk;" if k * phase_ns else f"  assign dclk[{k}] = clk;"
        for k in range(n)]
    tb = BOARD_TB.replace("@DIES@", "\n".join(clocks + dies))
    for k_, v in dict(N=n, L=lanes, TOKW=tokw, PLEN=len(prompt), STEPS=steps, STOP=stop, ID=f"{ID:08x}",
                      MULT=pll_mult).items():
        tb = tb.replace(f"@{k_}@", str(v))
    open(os.path.join(out, "tb_board.v"), "w").write(tb)
    with open(os.path.join(out, "prompt.hex"), "w") as fh:
        fh.writelines(f"{t:x}\n" for t in prompt)
    heavy = ["-j", "1", "--output-split", "4000", "-CFLAGS", "-O1"] if mask_rom else ["-j", "2", "-O2"]
    cmd = ["verilator", "--binary", *heavy, "--timing", "--top-module", "tb", "-Wno-fatal", "-Wno-lint", "-Wno-style",
           "--x-initial", "fast", "--unroll-count", "65536", "--unroll-stmts", "1000000", *defs,
           "tb_board.v", "sim_models_all.v", *srcs, "-o", "simv"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("verilator build failed:\n" + r.stderr[-4000:])
    r = subprocess.run(["./obj_dir/simv"], cwd=out, capture_output=True, text=True, timeout=timeout)
    if "SIM DONE" not in r.stdout:
        raise RuntimeError("simulation failed:\n" + (r.stdout + r.stderr)[-4000:])
    rows, ecc = [], {}
    for line in open(os.path.join(out, "board_out.txt")):
        if line.startswith("E "):
            _, k, val = line.split()
            ecc[int(k)] = dict(corrected=int(val) & 0xFFFF, uncorrectable=bool(int(val) >> 16 & 1))
            continue
        v = [int(x) for x in line.split()]
        if v:
            rows.append(dict(pos=v[0], cycles=v[1:-2], tok=v[-2], best=v[-1]))
    shutil.rmtree(os.path.join(out, "obj_dir"), ignore_errors=True)
    if rows:
        rows[-1]["ecc"] = ecc
    return rows, time.time() - t0


def _dedup_modules(text: str) -> str:
    out, seen = [], set()
    for m in re.finditer(r"module\s+(\w+).*?endmodule", text, re.S):
        if m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(m.group(0))
    return "\n".join(out) + "\n"
