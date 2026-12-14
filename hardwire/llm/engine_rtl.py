"""Verilog for the hardwired LLM engine (banked, scalable).

One token per `start` pulse:  tok_in, pos_in  ->  ... ->  done, tok_out (greedy argmax).

Scaling knobs (chosen by the compiler / planner):
  NB  weight-ROM banks.  Each bank holds every NB-th row of every matrix and has its
      own 8-lane multiply-accumulate unit; all banks read the same activation word,
      so NB rows are computed at once (the ROM is NB x 64 bits wide).
  AP  attention heads processed in parallel (each with its own score / softmax /
      weighted-sum lanes and divider).
  HW  = head_size / 8: words per head (any head size that is a multiple of 8).

ROMs (weights, requant constants, norm constants, LUTs, program) are initialised
with $readmemh; in silicon they are mask ROMs.  RAMs: residual (DIM x XW),
activations (rows of 8 x AB), KV cache (one word per layer and position holding
all KV heads, written in 8-lane slices), score buffer (SEQ x AP x 32).
Memories use combinational reads in this model.
"""
from __future__ import annotations

from .compiler import FIELDS, MODE, OP, P_LANES

TEMPLATE = r"""
// hardwire LLM engine (banked) - generated, do not edit
`default_nettype none
module llm_engine #(parameter MEMDIR = "./")(
  // ---- big memories live outside the core (mask ROM / SRAM macros) ----
  output wire [@WAW@-1:0] wrom_a,  input wire [@NB@*@R@*8*@WBL@-1:0] wrom_q,   // transformer weights, WBL-bit lanes
  output wire [@CAW@-1:0] crom_a,  input wire [@NB@*@R@*64-1:0] crom_q,        // int8 embedding / classifier rows
  output wire [@RQAW@-1:0] rq_a,   input wire [@NB@*24-1:0] rq_q,
  output wire [@KVAW@-1:0] kv_a,   output wire kv_we,  output wire [@KSLW@-1:0] kv_sl,   // PPC positions per word
  output wire [8*@AB@-1:0] k_d,    output wire [8*@AB@-1:0] v_d,
  input  wire [@PPC@*@KVD@*@AB@-1:0] k_q, input wire [@PPC@*@KVD@*@AB@-1:0] v_q,
  output wire [@SCAW@-1:0] sc_a,   output wire sc_we, output wire [@AP@*@PPC@*32-1:0] sc_d, input wire [@AP@*@PPC@*32-1:0] sc_q,
  output wire [@R@*8*@SLAW@-1:0] silu_a, input wire [@R@*8*16-1:0] silu_q,
  output wire [@R@*@ROAW@-1:0] rope_a, input wire [@R@*4*16-1:0] cos_q, input wire [@R@*4*16-1:0] sin_q,
  input  wire        clk,
  input  wire        rst_n,
  input  wire        start,
  input  wire [@TOKW@-1:0] tok_in,
  input  wire [@POSW@-1:0] pos_in,
  output reg         done,
  output reg  [@TOKW@-1:0] tok_out,
  output reg  signed [47:0] best_logit,
  output wire        busy,
  // ---- die-to-die interface (multi-die systems): residual, one activation vector, best logit so far
  input  wire [@DIM@*@XW@-1:0] x_in,  output wire [@DIM@*@XW@-1:0] x_out,
  input  wire [@DIM@*@AB@-1:0] a_in,  output wire [@DIM@*@AB@-1:0] a_out,
  input  wire signed [47:0] best_in, input wire [@TOKW@-1:0] besti_in
);
  localparam AB = @AB@, XW = @XW@, DIM = @DIM@, KVD = @KVD@, NH = @NH@, NKVH = @NKVH@, KVMUL = @KVMUL@;
  localparam HS = @HS@, HW = @HW@, SEQ = @SEQ@, RL = @RL@, MANT = @MANT@, NT = @NT@, ROPE_F = @ROPE_F@, UF = @UF@;
  localparam RECF = @RECF@, DIVM = @DIVM@, DIVS = @DIVS@, EPS = @EPS@, SLSH = @SLSH@, AOFF = @AOFF@;
  localparam IW = @IW@, NB = @NB@, AP = @AP@, NPASS = @NPASS@, KSL = @KSL@, WPC = @WPC@, PPC = @PPC@, WBL = @WBL@;
  localparam SEQG = SEQ / PPC, R = @R@;
  localparam NE = @NE@, TOPK = @TOPK@, GF = @GF@;        // mixture of experts (NE = 1: dense model)
  localparam RHS = @RHS@;                                 // rotary segment (head size; MLA: rope_dim)
  localparam RT = 8 * R;                                  // router logits compared per cycle in top-k
  // router kind: RSIG = 0 softmax over the top-k logits (Mixtral); RSIG = 1 sigmoid scores + selection
  // bias (DeepSeek-V3 / Kimi K2), gates normalized when RNORM; NGRP groups of GSZ experts, of which the
  // TKG groups with the largest sum of their two best choices compete
  localparam RSIG = @RSIG@, RNORM = @RNORM@, NGRP = @NGRP@, GSZ = NE / NGRP, TKG = @TKG@;
  localparam XROWS = ((DIM / 8 + R - 1) / R) * R;

  // ------------------------------------------------------------------ small read-only memories
  reg [IW-1:0]   prog  [0:@N_PROG@-1];
  reg [8*16-1:0] ncrom [0:@N_NC@/8-1];       // norm gains, 8 per word (padded by R rows)
  reg [24:0]     rsqrom [0:(1<<MANT)-1];
  reg [23:0]     rbrom  [0:@N_RB@-1];      // router selection bias (Q15), sigmoid routers
  reg [15:0]     exprom [0:(1<<UF)-1];
  initial begin
    $readmemh({MEMDIR, "prog.hex"}, prog);
    $readmemh({MEMDIR, "nc.hex"}, ncrom);
    $readmemh({MEMDIR, "rsq.hex"}, rsqrom);
    $readmemh({MEMDIR, "rb.hex"}, rbrom);
    $readmemh({MEMDIR, "exp2.hex"}, exprom);
  end

  // ------------------------------------------------------------------ RAMs
  reg [8*XW-1:0] xrow [0:XROWS-1];             // residual stream, 8 values per row
  localparam NROW = @N_ACT@ / 8 + R;            // + R rows so R-row reads never leave the array
  reg [8*AB-1:0] actm [0:NROW-1];
  genvar gio;
  generate for (gio = 0; gio < DIM / 8; gio = gio + 1) begin : dio
    assign x_out[8*XW*gio +: 8*XW] = xrow[gio];
    assign a_out[8*AB*gio +: 8*AB] = actm[@AOUT@ / 8 + gio];
  end endgenerate
  integer ii;
  initial begin
    for (ii = 0; ii < NROW; ii = ii + 1) actm[ii] = 0;   // padding lanes read as zero
    for (ii = 0; ii < XROWS; ii = ii + 1) xrow[ii] = 0;
  end

  // ------------------------------------------------------------------ instruction decode
  reg [11:0] pc;
  wire [IW-1:0] ins = prog[pc];
@DECODE@
  // ------------------------------------------------------------------ helpers
  function signed [AB-1:0] satab(input signed [63:0] v);
    satab = (v > $signed(64'sd1 <<< (AB-1)) - 1) ? ((1 <<< (AB-1)) - 1) :
            (v < -$signed(64'sd1 <<< (AB-1))) ? -(1 <<< (AB-1)) : v[AB-1:0];
  endfunction
  function signed [XW-1:0] satxw(input signed [63:0] v);
    satxw = (v > $signed(64'sd1 <<< (XW-1)) - 1) ? ((1 <<< (XW-1)) - 1) :
            (v < -$signed(64'sd1 <<< (XW-1))) ? -(1 <<< (XW-1)) : v[XW-1:0];
  endfunction
  function [6:0] bitlen(input [63:0] v);
    integer b;
    begin
      bitlen = 0;
      for (b = 0; b < 64; b = b + 1) if (v[b]) bitlen = b + 1;
    end
  endfunction
  function signed [AB-1:0] lane(input [8*AB-1:0] row, input [2:0] k);
    lane = row[AB*k +: AB];
  endfunction
  function signed [XW-1:0] xl(input [8*XW-1:0] row, input [2:0] k);
    xl = row[XW*k +: XW];
  endfunction

  // ------------------------------------------------------------------ state
  localparam S_IDLE = 0, S_FETCH = 1, S_EMB = 2, S_N1 = 3, S_N2 = 4, S_N3 = 5, S_MV = 6, S_MVF = 7,
             S_ROPE = 8, S_KV = 9, S_A1 = 10, S_A2 = 11, S_DIV = 12, S_A4 = 13, S_SILU = 14, S_DONE = 15,
             S_AQ = 16, S_TK = 17, S_TG = 18, S_TD = 19, S_GS = 20, S_GK = 21, S_TO = 22, S_XI = 23;
  reg [4:0] st;
  assign busy = (st != S_IDLE);
  reg [@TOKW@-1:0] tok;
  reg [@POSW@-1:0] pos;
  reg [15:0] i;            // element / row-group counter
  reg [11:0] wi;           // word counter inside a row
  reg [11:0] w;            // word inside a head
  reg [7:0]  hp;           // attention pass (AP heads each)
  reg [@POSW@:0] t;        // attention position
  reg signed [47:0] acc [0:NB-1];
  reg [47:0] ss;
  reg [24:0] r;
  reg signed [AB-1:0] qreg [0:AP*HS-1];
  reg signed [31:0] sacc [0:AP*PPC-1];
  reg signed [31:0] smax [0:AP-1];
  reg [31:0] esum [0:AP-1];
  reg signed [47:0] num [0:AP*HS-1];
  reg [31:0] dq [0:AP-1];
  reg [31:0] drem [0:AP-1];
  reg [5:0]  dcnt;
  // ---- mixture of experts: router logits, chosen experts, gate exponents and reciprocal
  reg signed [AB-1:0] rlog [0:NE-1];
  reg [15:0] sel [0:TOPK-1];
  reg [NE-1:0] used;
  reg [15:0] egs [0:TOPK-1];
  reg [31:0] gsum, grec, gdr;
  reg [15:0] tj, te, tbi;
  reg signed [31:0] tbest;
  reg signed [AB-1:0] rmaxl;             // largest chosen logit (softmax gates)
  reg [15:0] tc;
  reg [15:0] xlo, xhi;                   // experts of this layer held by this die: [xlo, xhi)
  reg signed [31:0] gb1, gb2;            // best two choices of the group being scanned
  reg gh1, gh2;
  reg [7:0] tgi;
  reg signed [31:0] gsc [0:NGRP-1];      // group scores
  reg [NGRP-1:0] gmask;                  // groups allowed to compete
  reg thave;
  reg signed [47:0] best;
  reg [@TOKW@-1:0] besti;
  integer k, a, b;

  // ---------------- activation row-read ports: A (R rows: matvec / q / k / rope / h1), B (R rows: v / h3)
  reg [15:0] rowa_a, rowb_a;
  always @* begin
    case (st)
      S_MV:    rowa_a = (f_a >> 3) + wi * R;
      S_AQ:    rowa_a = (f_a >> 3) + hp * (AP * HW) + i * R;
      S_KV:    rowa_a = (f_a >> 3) + i;
      S_ROPE:  rowa_a = (f_a >> 3) + i * R;
      S_SILU:  rowa_a = (f_a >> 3) + i * R;
      S_N1:    rowa_a = (f_a >> 3) + i * R;     // NORM of an activation vector (mode ASRC)
      S_N3:    rowa_a = (f_a >> 3) + i * R;
      default: rowa_a = 0;
    endcase
    rowb_a = (st == S_KV) ? ((f_c >> 3) + i) : ((f_c >> 3) + i * R);
  end
  wire [8*AB-1:0] rowA [0:R-1];
  wire [8*AB-1:0] rowB [0:R-1];
  genvar gr;
  generate for (gr = 0; gr < R; gr = gr + 1) begin : rport
    assign rowA[gr] = actm[rowa_a + gr];
    assign rowB[gr] = actm[rowb_a + gr];
  end endgenerate
  wire [8*AB-1:0] rowa = rowA[0];
  wire [8*AB-1:0] rowb = rowB[0];

  // ---------------- matvec datapath: NB banks x (8 x R) lanes, all reading the same R activation rows
  // The weight / classifier / requantization ROMs are synchronous (address registered on the
  // clock edge, data valid the next cycle, as in a precharged mask ROM). The core therefore
  // presents the address of the word it will consume in the NEXT cycle: no wait states.
  reg [15:0] ni;
  reg [11:0] nwi;
  always @* begin
    ni = i; nwi = wi;
    case (st)
      S_FETCH: begin ni = 0; nwi = 0; end
      S_MV:    if (wi == f_cw - 1) begin nwi = 0; ni = i + 1; end else nwi = wi + 1;
      S_EMB:   ni = i + 1;
      default: ;
    endcase
  end
  wire emb_next = (st == S_EMB) || (st == S_FETCH && f_op == @OP_EMBED@);
  // embedding rows [b, e) on this die (e = 0: all): the token's row index on this die
  wire [@TOKW@:0] etok = tok - f_b;
  wire emb_here = (tok >= f_b) && (f_e == 0 || tok < f_e);
  // expert matvec (l = slot + 1): weights and requant constants of expert sel[slot]
  wire xind = (f_op == @OP_MATVEC@) && (f_l != 0);
  wire [15:0] xslot = xind ? (f_l - 1) : 16'd0;
  wire [15:0] xexp = sel[xslot];
  wire [47:0] xoff_w = xind ? (xexp - xlo) * f_c * f_cw : 48'd0;
  wire [47:0] xoff_rq = xind ? (xexp - xlo) * f_c : 48'd0;
  // expert slot whose expert lives on another die: its instructions are skipped
  wire xskip = (f_op == @OP_MATVEC@ || f_op == @OP_SILU@) && (f_l != 0) &&
               (sel[f_l - 1] < xlo || sel[f_l - 1] >= xhi);
  assign wrom_a = f_w + xoff_w + ni * f_cw + nwi;
  assign crom_a = emb_next ? (f_w + (etok / NB) * f_cw + ni) : (f_w + ni * f_cw + nwi);
  wire use_c = (f_mode == @MODE_LOGITS@);
  assign rq_a = emb_next ? (f_rq + etok / NB) : (f_rq + xoff_rq + ni);
  // gate of the expert slot: (e * rec + round) >> (RECF - GF), Q GF
  wire [63:0] gate_w = ({48'd0, egs[xslot]} * {32'd0, grec} + (64'd1 << (RECF - GF - 1))) >> (RECF - GF);
  wire signed [63:0] gate = $signed(gate_w);
  wire signed [63:0] bfin [0:NB-1];
  wire signed [63:0] bprod [0:NB-1];
  wire signed [63:0] bq [0:NB-1];
  genvar gb;
  generate for (gb = 0; gb < NB; gb = gb + 1) begin : bank
    reg signed [31:0] s;
    integer kk, jj;
    always @* begin
      s = 0;
      for (jj = 0; jj < R; jj = jj + 1)
        for (kk = 0; kk < 8; kk = kk + 1)
          s = s + (use_c ? $signed(crom_q[gb*R*64 + jj*64 + 8*kk +: 8])
                         : $signed(wrom_q[gb*R*8*WBL + jj*8*WBL + WBL*kk +: WBL])) * lane(rowA[jj], kk);
    end
    wire [23:0] rw = rq_q[gb*24 +: 24];
    assign bfin[gb] = acc[gb] + s;
    assign bprod[gb] = bfin[gb] * $signed({1'b0, rw[16:0]});
    assign bq[gb] = (bprod[gb] + ((rw[23:17] == 0) ? 64'sd0 : (64'sd1 <<< (rw[23:17] - 1)))) >>> rw[23:17];
  end endgenerate

  // ---------------- router choice values: RT experts per cycle. Sigmoid routers look the sigmoid of the
  // logit up in the SiLU-table ROM (its 8R read ports) and add the expert's selection bias.
  wire rsel = RSIG && (st == S_TK || st == S_TG || st == S_GS);
  wire [@SLAW@-1:0] radr [0:RT-1];
  wire signed [31:0] rcv [0:RT-1];       // choice value of expert ridx[q]
  wire [31:0] ridx [0:RT-1];
  genvar gq2;
  generate for (gq2 = 0; gq2 < RT; gq2 = gq2 + 1) begin : rch
    assign ridx[gq2] = (st == S_TG) ? sel[tj] : (st == S_GS) ? (tgi * GSZ + te + gq2) : (te + gq2);
    wire [31:0] rix = (ridx[gq2] < NE) ? ridx[gq2] : 0;
    wire signed [AB-1:0] lg = rlog[rix];
    assign radr[gq2] = f_lut + {{(32-AB){1'b0}}, ~lg[AB-1], lg[AB-2:0]};   // lg + 2^(AB-1)
    wire signed [15:0] sg = silu_q[16*gq2 +: 16];
    wire signed [23:0] bs = rbrom[f_c + rix];
    assign rcv[gq2] = RSIG ? ($signed({{16{sg[15]}}, sg}) + $signed({{8{bs[23]}}, bs})) : $signed({{(32-AB){lg[AB-1]}}, lg});
  end endgenerate

  // ---------------- vector units: R rows x 8 lanes per cycle (embedding, rmsnorm, silu*h3, rope)
  wire [@NBW@-1:0] ebank = etok % NB;
  wire [23:0] erq = rq_q[ebank*24 +: 24];
  wire [8*XW-1:0] emb_row [0:R-1];
  wire [8*AB-1:0] norm_row [0:R-1];
  wire [8*AB-1:0] silu_row [0:R-1];
  wire [8*AB-1:0] rope_row [0:R-1];
  wire signed [47:0] sqr [0:R-1];
  wire nact = (f_op == @OP_NORM@) && (f_mode == @MODE_ASRC@);
  wire [15:0] nlen = nact ? f_n : DIM;
  genvar gl;
  generate for (gr = 0; gr < R; gr = gr + 1) begin : vr
    wire [63:0] eword = crom_q[ebank*R*64 + gr*64 +: 64];
    // norm source: the residual row, or (mode ASRC) the activation row sign-extended to XW bits
    wire [8*XW-1:0] xres = xrow[i*R + gr];
    wire [8*XW-1:0] xact;
    for (gl = 0; gl < 8; gl = gl + 1) begin : xa
      wire signed [AB-1:0] av = rowA[gr][AB*gl +: AB];
      assign xact[XW*gl +: XW] = {{(XW-AB){av[AB-1]}}, av};
    end
    wire [8*XW-1:0] xr = nact ? xact : xres;
    wire [8*16-1:0] ncw = ncrom[(f_c >> 3) + i*R + gr];
    wire [8*AB-1:0] ra_row = rowA[gr];
    wire [8*AB-1:0] rb_row = rowB[gr];
    wire [8*XW-1:0] erow;
    wire [8*AB-1:0] nrow, srow, prow;
    assign emb_row[gr] = erow;
    assign norm_row[gr] = nrow;
    assign silu_row[gr] = srow;
    assign rope_row[gr] = prow;
    for (gl = 0; gl < 8; gl = gl + 1) begin : vl
      // embedding lane
      wire signed [7:0] ev8 = eword[8*gl +: 8];
      wire signed [63:0] ep = ev8 * $signed({1'b0, erq[16:0]});
      wire signed [63:0] eq = (ep + ((erq[23:17] == 0) ? 64'sd0 : (64'sd1 <<< (erq[23:17] - 1)))) >>> erq[23:17];
      assign erow[XW*gl +: XW] = satxw(eq);
      // norm lane
      wire signed [XW-1:0] x = xr[XW*gl +: XW];
      wire signed [63:0] tn = ($signed({{(64-XW){x[XW-1]}}, x}) * $signed({39'd0, r})) >>> (RL - NT);
      wire signed [15:0] cn = ncw[16*gl +: 16];
      wire signed [63:0] yn = (tn * cn + (64'sd1 <<< (f_S - 1))) >>> f_S;
      assign nrow[AB*gl +: AB] = satab(yn);
      // silu lane
      wire signed [AB-1:0] h1 = ra_row[AB*gl +: AB];
      wire signed [AB-1:0] h3 = rb_row[AB*gl +: AB];
      wire signed [17:0] sx = (h1 >>> SLSH) + AOFF;
      assign silu_a[@SLAW@*(gr*8 + gl) +: @SLAW@] = rsel ? radr[gr*8 + gl] : f_lut + sx[15:0];
      wire signed [15:0] sl = silu_q[16*(gr*8 + gl) +: 16];
      wire signed [63:0] hp_ = sl * h3 * $signed({1'b0, f_M});
      wire signed [63:0] hq = (hp_ + ((f_S == 0) ? 64'sd0 : (64'sd1 <<< (f_S - 1)))) >>> f_S;
      assign srow[AB*gl +: AB] = satab(hq);
    end
    for (gl = 0; gl < 4; gl = gl + 1) begin : rp
      wire signed [AB-1:0] ra = ra_row[AB*(2*gl) +: AB];
      wire signed [AB-1:0] rb = ra_row[AB*(2*gl+1) +: AB];
      wire signed [15:0] rc = cos_q[gr*64 + 16*gl +: 16];
      wire signed [15:0] rs = sin_q[gr*64 + 16*gl +: 16];
      wire signed [63:0] r0 = (ra * rc - rb * rs + (64'sd1 <<< (ROPE_F - 1))) >>> ROPE_F;
      wire signed [63:0] r1 = (ra * rs + rb * rc + (64'sd1 <<< (ROPE_F - 1))) >>> ROPE_F;
      assign prow[AB*(2*gl) +: AB] = satab(r0);
      assign prow[AB*(2*gl+1) +: AB] = satab(r1);
    end
    // rope table word: 4 consecutive frequencies of this row
    assign rope_a[@ROAW@*gr +: @ROAW@] = pos * (RHS/8) + (((i*R + gr)*8) % RHS) / 8;
    reg signed [47:0] sq;
    integer kq;
    always @* begin
      sq = 0;
      for (kq = 0; kq < 8; kq = kq + 1) sq = sq + xl(xr, kq) * xl(xr, kq);
    end
    assign sqr[gr] = sq;
  end endgenerate
  reg signed [47:0] sq8;
  integer kr;
  always @* begin
    sq8 = 0;
    for (kr = 0; kr < R; kr = kr + 1) if ((i*R + kr) * 8 < nlen) sq8 = sq8 + sqr[kr];
  end

  // ---------------- rmsnorm: 1/sqrt from the sum of squares
  wire [63:0] mean = nact ? (((ss * f_M) >> DIVS) + f_w) : (((ss * DIVM) >> DIVS) + EPS);
  wire [63:0] mean1 = (mean == 0) ? 64'd1 : mean;
  wire [6:0]  nb = bitlen(mean1);
  wire [6:0]  e0 = (nb > MANT) ? (nb - MANT) : 7'd0;
  wire [6:0]  ee = e0 + {6'd0, e0[0]};
  wire [63:0] mm = mean1 >> ee;
  wire [24:0] rnew = rsqrom[mm[MANT-1:0]] >> (ee >> 1);
  // ---------------- KV cache: one word per (layer, group of PPC positions), all KV heads,
  //                  written per 8-lane slice: slice = (pos % PPC) * KSL + i
  //                  each attention layer owns a ring of KWIN positions (its sliding window, or the
  //                  whole context) at word KBASE: position p lives in slot p % KWIN, so a window
  //                  costs only W positions of memory however long the text gets
@KVFUNCS@
  wire [31:0] kwin = kvwin(f_l);
  wire [31:0] kbase = kvbase(f_l);
  wire [31:0] kslot = pos % kwin;
  wire [31:0] lastp = (pos < kwin) ? pos : kwin - 1;     // slots 0..lastp hold the attended positions
  assign kv_a = (st == S_KV) ? (kbase + kslot / PPC) : (kbase + t);
  assign kv_we = (st == S_KV);
  assign kv_sl = (kslot % PPC) * KSL + i;
  assign k_d = rowa;
  assign v_d = rowb;

  // ---------------- attention: AP heads x PPC positions in parallel (t counts groups of PPC positions)
  wire signed [31:0] scnew [0:AP*PPC-1];
  wire [15:0] ev [0:AP*PPC-1];
  wire [WPC*8*AB-1:0] vword [0:AP*PPC-1];
  genvar ga, gp;
  generate for (ga = 0; ga < AP; ga = ga + 1) begin : head
    wire [7:0] hh = hp * AP + ga;
    wire [7:0] kvh = hh / KVMUL;
    wire [15:0] slot = kvh * HW + w;
    for (gp = 0; gp < PPC; gp = gp + 1) begin : pp
      wire [WPC*8*AB-1:0] kword = k_q[gp*KVD*AB + slot*8*AB +: WPC*8*AB];
      assign vword[ga*PPC + gp] = v_q[gp*KVD*AB + slot*8*AB +: WPC*8*AB];
      reg signed [31:0] part;
      integer kk;
      always @* begin
        part = 0;
        for (kk = 0; kk < 8*WPC; kk = kk + 1)
          part = part + qreg[ga*HS + w*8 + kk] * $signed(kword[AB*kk +: AB]);
      end
      assign scnew[ga*PPC + gp] = sacc[ga*PPC + gp] + part;
      assign sc_d[(ga*PPC + gp)*32 +: 32] = scnew[ga*PPC + gp];
      wire valid = (t * PPC + gp) <= lastp;
      wire signed [31:0] dsc = smax[ga] - $signed(sc_q[(ga*PPC + gp)*32 +: 32]);
      wire [63:0] uu = ($signed({32'd0, dsc}) * $signed({1'b0, f_M})) >>> f_S;
      wire [63:0] ip = uu >> UF;
      assign ev[ga*PPC + gp] = (!valid || ip >= 16) ? 16'd0 : (exprom[uu[UF-1:0]] >> ip[4:0]);
    end
  end endgenerate
  assign sc_a = t;
  assign sc_we = (st == S_A1) && (w + WPC >= HW);
  wire last_group = (t + 1) * PPC > lastp;

  // ------------------------------------------------------------------ control
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; pc <= 0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: if (start) begin tok <= tok_in; pos <= pos_in; pc <= 0; st <= S_FETCH; end
        S_FETCH: begin
`ifdef TRACE
          $display("TRACE pc=%0d op=%0d x0=%0d x1=%0d xl=%0d a0=%0d a1=%0d aq0=%0d ak0=%0d av0=%0d att0=%0d h1=%0d hb0=%0d xf0=%0d",
            pc, f_op, xl(xrow[0], 0), xl(xrow[0], 1), xl(xrow[DIM/8-1], 7), lane(actm[@L_XB@/8], 0), lane(actm[@L_XB@/8], 1), lane(actm[@L_Q@/8], 0), lane(actm[@L_K@/8], 0), lane(actm[@L_V@/8], 0), lane(actm[@L_ATT@/8], 0),
            lane(actm[@L_H1@/8], 0), lane(actm[@L_HB@/8], 0), lane(actm[@L_XF@/8], 0));
`endif
          i <= 0; wi <= 0; ss <= 0; hp <= 0; t <= 0; w <= 0;
          for (b = 0; b < NB; b = b + 1) acc[b] <= 0;
          if (f_op == @OP_ROUTE@) begin xlo <= f_b; xhi <= (f_e == 0) ? NE : f_e; end
          if (xskip || (f_op == @OP_EMBED@ && !emb_here)) pc <= pc + 1;    // not ours: next instruction
          else case (f_op)
            @OP_EMBED@:   st <= S_EMB;
            @OP_NORM@:    st <= S_N1;
            @OP_MATVEC@:  begin
              st <= S_MV;
              if (f_b != 0 && f_mode == @MODE_LOGITS@) begin best <= best_in; besti <= besti_in; end   // continue
              else begin best <= -48'sd1 <<< 46; besti <= 0; end
            end
            @OP_XIN@:     begin st <= S_XI; if (f_mode[2]) begin best_logit <= best_in; tok_out <= besti_in; end end
            @OP_ROUTE@:   st <= S_MV;
            @OP_ROPE@:    st <= S_ROPE;
            @OP_KVSTORE@: st <= S_KV;
            @OP_ATTN@:    begin st <= S_AQ; for (a = 0; a < AP; a = a + 1) smax[a] <= -32'sd2147483647; end
            @OP_SILU@:    st <= S_SILU;
            default:      st <= S_DONE;
          endcase
        end
        // die input: residual and / or one activation vector, R rows per cycle
        S_XI: begin
          for (b = 0; b < R; b = b + 1)
            if ((i*R + b) * 8 < DIM) begin
              if (f_mode[0]) xrow[i*R + b] <= x_in[8*XW*(i*R + b) +: 8*XW];
              if (f_mode[1]) actm[(f_b >> 3) + i*R + b] <= a_in[8*AB*(i*R + b) +: 8*AB];
            end
          if ((i + 1) * R * 8 >= DIM) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_EMB: begin
          for (b = 0; b < R; b = b + 1) if ((i*R + b) * 8 < f_n) xrow[i*R + b] <= emb_row[b];
          if ((i + 1) * R * 8 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_N1: begin
          ss <= ss + sq8;
          if ((i + 1) * R * 8 >= nlen) st <= S_N2; else i <= i + 1;
        end
        S_N2: begin r <= rnew; i <= 0; st <= S_N3; end
        S_N3: begin
          for (b = 0; b < R; b = b + 1) if ((i*R + b) * 8 < f_n) actm[(f_b >> 3) + i*R + b] <= norm_row[b];
          if ((i + 1) * R * 8 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        // matvec: row groups (NB rows at once) x words
        S_MV: begin : mvb
          reg signed [63:0] tb;
          reg [@TOKW@-1:0] ti;
          reg [31:0] rr;
          if (wi == f_cw - 1) begin
            wi <= 0;
            tb = best; ti = besti;
            for (b = 0; b < NB; b = b + 1) begin
              rr = i * NB + b;
              acc[b] <= 0;
              if (rr < f_n) begin
                if (f_op == @OP_ROUTE@) rlog[rr] <= satab(bq[b]);
                else case (f_mode)
                  // ACT with e != 0 (and no expert slot): rows in blocks of e, block j written at b + j * c
                  @MODE_ACT@:    actm[(f_b + ((f_e != 0 && f_l == 0) ? ((rr / f_e) * f_c + rr % f_e) : rr)) >> 3]
                                     [AB*(((f_e != 0 && f_l == 0) ? (rr % f_e) : rr) & 7) +: AB] <= satab(bq[b]);
                  @MODE_RESADD@: xrow[rr >> 3][XW*(rr & 7) +: XW] <= satxw(xl(xrow[rr >> 3], rr & 7) + bq[b]);
                  @MODE_GRES@:   xrow[rr >> 3][XW*(rr & 7) +: XW] <= satxw(xl(xrow[rr >> 3], rr & 7) +
                                   ((bq[b] * gate + (64'sd1 <<< (GF - 1))) >>> GF));
                  default: if (bprod[b] > tb) begin tb = bprod[b]; ti = rr + f_e; end
                endcase
              end
            end
            best <= tb; besti <= ti;
            if ((i + 1) * NB >= f_n) st <= S_MVF; else i <= i + 1;
          end else begin
            for (b = 0; b < NB; b = b + 1) acc[b] <= bfin[b];
            wi <= wi + 1;
          end
        end
        S_MVF: begin
          if (f_op == @OP_ROUTE@) begin
            tj <= 0; te <= 0; thave <= 1'b0; used <= 0; gmask <= {NGRP{1'b1}};
            if (NGRP > 1) begin st <= S_GS; tgi <= 0; gh1 <= 1'b0; gh2 <= 1'b0; end else st <= S_TK;
          end else begin
            if (f_mode == @MODE_LOGITS@) begin tok_out <= besti; best_logit <= best; end
            pc <= pc + 1; st <= S_FETCH;
          end
        end
        // top-k: TOPK scans over the NE router logits, RT per cycle, in ascending order with a strict
        // comparison (ties -> lowest index)
        S_TK: begin : tkb
          reg signed [31:0] bv;
          reg [15:0] bi;
          reg bh;
          integer q;
          bv = tbest; bi = tbi; bh = thave;
          for (q = 0; q < RT; q = q + 1)
            if (te + q < NE)
              if (!used[te + q] && gmask[(te + q) / GSZ] && (!bh || rcv[q] > bv)) begin
                bv = rcv[q]; bi = te + q; bh = 1'b1;
              end
          if (te + RT >= NE) begin
            used[bi] <= 1'b1;
            if (tj == 0) rmaxl <= rlog[bi];
            thave <= 1'b0; te <= 0;
            if (tj == TOPK - 1) begin st <= S_TO; tc <= 0; end else tj <= tj + 1;
          end else begin
            tbest <= bv; tbi <= bi; thave <= bh;
            te <= te + RT;
          end
        end
        // chosen experts in ascending order (RT per cycle): a layer split over dies adds its experts
        // to the residual in the same order on every die
        S_TO: begin : tob
          reg [15:0] cn;
          integer q;
          cn = tc;
          for (q = 0; q < RT; q = q + 1)
            if (te + q < NE && used[te + q]) begin sel[cn] <= te + q; cn = cn + 1; end
          tc <= cn;
          if (te + RT >= NE) begin st <= S_TG; tj <= 0; gsum <= 0; te <= 0; end else te <= te + RT;
        end
        // gate exponents: e_j = 2^-(u) via the exp2 table, u = (logit_max - logit_j) * M >> S
        S_TG: begin : tgb
          reg signed [63:0] gd, gu;
          reg [63:0] gip;
          reg [15:0] ge;
          gd = rmaxl - rlog[sel[tj]];
          gu = (gd * $signed({1'b0, f_M})) >>> f_S;
          gip = gu >> UF;
          ge = RSIG ? silu_q[15:0] : (gip >= 16) ? 16'd0 : (exprom[gu[UF-1:0]] >> gip[4:0]);
          egs[tj] <= ge;
          gsum <= gsum + ge;
          if (tj == TOPK - 1) begin
            if (RSIG && !RNORM) begin grec <= 32'd1 << (RECF - 15); pc <= pc + 1; st <= S_FETCH; end
            else begin st <= S_TD; dcnt <= 31; grec <= 0; gdr <= 0; end
          end else tj <= tj + 1;
        end
        // rec = 2^RECF / sum of the gate exponents (restoring divider, one bit per cycle)
        S_TD: begin : tdb
          reg [32:0] trial;
          reg [31:0] remx;
          remx = {gdr[30:0], (dcnt == RECF) ? 1'b1 : 1'b0};
          trial = {1'b0, remx} - {1'b0, (gsum == 0) ? 32'd1 : gsum};
          if (!trial[32]) begin gdr <= trial[31:0]; grec <= {grec[30:0], 1'b1}; end
          else begin gdr <= remx; grec <= {grec[30:0], 1'b0}; end
          if (dcnt == 0) begin pc <= pc + 1; st <= S_FETCH; end else dcnt <= dcnt - 1;
        end
        // group scores: the sum of the two best choices of each group, RT experts per cycle
        S_GS: begin : gsb
          reg signed [31:0] v1, v2;
          reg k1, k2;
          integer q;
          v1 = gb1; v2 = gb2; k1 = gh1; k2 = gh2;
          for (q = 0; q < RT; q = q + 1)
            if (te + q < GSZ) begin
              if (!k1 || rcv[q] > v1) begin v2 = v1; k2 = k1; v1 = rcv[q]; k1 = 1'b1; end
              else if (!k2 || rcv[q] > v2) begin v2 = rcv[q]; k2 = 1'b1; end
            end
          if (te + RT >= GSZ) begin
            gsc[tgi] <= v1 + v2;
            gh1 <= 1'b0; gh2 <= 1'b0; te <= 0;
            if (tgi == NGRP - 1) begin st <= S_GK; tj <= 0; gmask <= 0; end else tgi <= tgi + 1;
          end else begin
            gb1 <= v1; gb2 <= v2; gh1 <= k1; gh2 <= k2; te <= te + RT;
          end
        end
        // keep the TKG best groups (ties: lowest index), one per cycle
        S_GK: begin : gkb
          reg signed [31:0] bv;
          reg [7:0] bi;
          reg bh;
          integer q;
          bh = 1'b0; bv = 0; bi = 0;
          for (q = 0; q < NGRP; q = q + 1)
            if (!gmask[q] && (!bh || gsc[q] > bv)) begin bv = gsc[q]; bi = q; bh = 1'b1; end
          gmask[bi] <= 1'b1;
          if (tj == TKG - 1) begin st <= S_TK; tj <= 0; te <= 0; thave <= 1'b0; end else tj <= tj + 1;
        end
        S_ROPE: begin
          for (b = 0; b < R; b = b + 1) if ((i*R + b) * 8 < f_n) actm[(f_a >> 3) + i*R + b] <= rope_row[b];
          if ((i + 1) * R * 8 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_KV: begin
          if (i == KSL - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        // load q of this pass's AP heads into registers
        S_AQ: begin       // R activation rows (8R query values) per cycle
          for (b = 0; b < R; b = b + 1)
            if (i*R + b < AP*HW)
              for (k = 0; k < 8; k = k + 1) qreg[(i*R + b)*8 + k] <= lane(rowA[b], k);
          if ((i + 1) * R >= AP*HW) begin
            i <= 0; t <= 0; w <= 0; st <= S_A1;
            for (a = 0; a < AP*PPC; a = a + 1) sacc[a] <= 0;
          end else i <= i + 1;
        end
        // pass 1: scores + running max (HW/WPC cycles per group of PPC positions)
        S_A1: begin : a1b
          reg signed [31:0] tmax;
          for (a = 0; a < AP; a = a + 1) begin
            tmax = smax[a];
            for (b = 0; b < PPC; b = b + 1) begin
              if (w + WPC >= HW) begin
                if ((t * PPC + b) <= lastp && scnew[a*PPC + b] > tmax) tmax = scnew[a*PPC + b];
                sacc[a*PPC + b] <= 0;
              end else sacc[a*PPC + b] <= scnew[a*PPC + b];
            end
            smax[a] <= tmax;
          end
          if (w + WPC >= HW) begin
            w <= 0;
            if (last_group) begin
              t <= 0; st <= S_A2;
              for (a = 0; a < AP; a = a + 1) esum[a] <= 0;
              for (k = 0; k < AP*HS; k = k + 1) num[k] <= 0;
            end else t <= t + 1;
          end else w <= w + WPC;
        end
        // pass 2: exp, sum, weighted V (PPC positions per cycle)
        S_A2: begin : a2b
          reg [31:0] es;
          reg signed [47:0] nv;
          for (a = 0; a < AP; a = a + 1) begin
            es = 0;
            for (b = 0; b < PPC; b = b + 1) es = es + ev[a*PPC + b];
            if (w == 0) esum[a] <= esum[a] + es;
            for (k = 0; k < 8*WPC; k = k + 1) begin
              nv = num[a*HS + w*8 + k];
              for (b = 0; b < PPC; b = b + 1)
                nv = nv + $signed({1'b0, ev[a*PPC + b]}) * $signed(vword[a*PPC + b][AB*k +: AB]);
              num[a*HS + w*8 + k] <= nv;
            end
          end
          if (w + WPC >= HW) begin
            w <= 0;
            if (last_group) begin
              st <= S_DIV; dcnt <= 31;
              for (a = 0; a < AP; a = a + 1) begin dq[a] <= 0; drem[a] <= 0; end
            end else t <= t + 1;
          end else w <= w + WPC;
        end
        // rec = 2^RECF / esum  (AP restoring dividers, one bit per cycle)
        S_DIV: begin : divb
          reg [32:0] trial;
          reg [31:0] remx, dr, dqo;
          for (a = 0; a < AP; a = a + 1) begin
            dr = drem[a]; dqo = dq[a];
            remx = {dr[30:0], (dcnt == RECF) ? 1'b1 : 1'b0};
            trial = {1'b0, remx} - {1'b0, esum[a]};
            if (!trial[32]) begin drem[a] <= trial[31:0]; dq[a] <= {dqo[30:0], 1'b1}; end
            else begin drem[a] <= remx; dq[a] <= {dqo[30:0], 1'b0}; end
          end
          if (dcnt == 0) begin st <= S_A4; i <= 0; end else dcnt <= dcnt - 1;
        end
        // outputs of the pass, 8 elements (one activation row) per cycle
        S_A4: begin : a4b     // R output rows per cycle
          reg signed [63:0] ao;
          reg [31:0] dsel, el;
          reg [8*AB-1:0] orow;
          for (b = 0; b < R; b = b + 1)
            if (i*R + b < AP*HS/8) begin
              for (k = 0; k < 8; k = k + 1) begin
                el = (i*R + b) * 8 + k;
                dsel = dq[el / HS];
                ao = num[el];
                ao = ao * $signed({1'b0, dsel[16:0]});
                ao = (ao + (64'sd1 <<< (RECF - 1))) >>> RECF;
                orow[AB*k +: AB] = satab(ao);
              end
              actm[(f_b >> 3) + hp * (AP * HS / 8) + i*R + b] <= orow;
            end
          if ((i + 1) * R >= AP*HS/8) begin
            i <= 0;
            if (hp == NPASS - 1) begin pc <= pc + 1; st <= S_FETCH; end
            else begin
              hp <= hp + 1; st <= S_AQ;
              for (a = 0; a < AP; a = a + 1) smax[a] <= -32'sd2147483647;
            end
          end else i <= i + 1;
        end
        S_SILU: begin
          for (b = 0; b < R; b = b + 1) if ((i*R + b) * 8 < f_n) actm[(f_b >> 3) + i*R + b] <= silu_row[b];
          if ((i + 1) * R * 8 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_DONE: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

// ---------------------------------------------------------------------- memories
// Behavioural models. In silicon: wrom/crom/rq = synchronous mask ROM macros (hardwire.rom),
// silu/rope = small logic tables, kv/score = SRAM macros.
module llm_mems #(parameter MEMDIR = "./")(
  input  wire clk,
  input  wire [@WAW@-1:0] wrom_a, output wire [@NB@*@R@*8*@WBL@-1:0] wrom_q,
  input  wire [@CAW@-1:0] crom_a, output wire [@NB@*@R@*64-1:0] crom_q,
  input  wire [@RQAW@-1:0] rq_a,  output wire [@NB@*24-1:0] rq_q,
  input  wire [@KVAW@-1:0] kv_a,  input wire kv_we, input wire [@KSLW@-1:0] kv_sl,
  input  wire [8*@AB@-1:0] k_d,   input wire [8*@AB@-1:0] v_d,
  output wire [@PPC@*@KVD@*@AB@-1:0] k_q, output wire [@PPC@*@KVD@*@AB@-1:0] v_q,
  input  wire [@SCAW@-1:0] sc_a,  input wire sc_we, input wire [@AP@*@PPC@*32-1:0] sc_d, output wire [@AP@*@PPC@*32-1:0] sc_q,
  input  wire [@R@*8*@SLAW@-1:0] silu_a, output wire [@R@*8*16-1:0] silu_q,
  input  wire [@R@*@ROAW@-1:0] rope_a, output wire [@R@*4*16-1:0] cos_q, output wire [@R@*4*16-1:0] sin_q,
  output wire rom_ce, output wire rom_ue
);
  reg [@NB@*@R@*8*@WBL@-1:0] wrom [0:@N_WM@-1];
  reg [@NB@*@R@*64-1:0] crom [0:@N_C@-1];
  reg [@NB@*24-1:0] rqrom [0:@N_RQ@-1];
  reg [15:0] silurom [0:@N_SILU@-1];
  reg [4*16-1:0] cosrom [0:@SEQ@*@RHS@/8-1];
  reg [4*16-1:0] sinrom [0:@SEQ@*@RHS@/8-1];
  reg [@PPC@*@KVD@*@AB@-1:0] kc [0:@KVG@-1];
  // latent attention (VFK = 1): values are read from the key cache, no value cache
  reg [@PPC@*@KVD@*@AB@-1:0] vc [0:(@VFK@ ? 1 : @KVG@)-1];
  reg [@AP@*@PPC@*32-1:0] scb [0:@SEQ@/@PPC@-1];
  initial begin
    if (@N_W@ > 0) $readmemh({MEMDIR, "wrom.hex"}, wrom);
    $readmemh({MEMDIR, "crom.hex"}, crom);
    $readmemh({MEMDIR, "rq.hex"}, rqrom);
    $readmemh({MEMDIR, "silu.hex"}, silurom);
    $readmemh({MEMDIR, "cos.hex"}, cosrom);
    $readmemh({MEMDIR, "sin.hex"}, sinrom);
  end
`ifdef MASK_ROM
  // generated mask-ROM banks (hardwire.rom.emit): same one-cycle synchronous behaviour
  // with ECC (hardwire.rom.emit ecc=True) each read is corrected; ce/ue flag a corrected or an
  // uncorrectable read of the word that just came out
  wire [2:0] ce3, ue3;
  llm_wrom u_wrom (.clk(clk), .a(wrom_a), .q(wrom_q), .ce(ce3[0]), .ue(ue3[0]));
  llm_crom u_crom (.clk(clk), .a(crom_a), .q(crom_q), .ce(ce3[1]), .ue(ue3[1]));
  llm_rqrom u_rqrom (.clk(clk), .a(rq_a), .q(rq_q), .ce(ce3[2]), .ue(ue3[2]));
  assign rom_ce = |ce3;
  assign rom_ue = |ue3;
`else
  assign rom_ce = 1'b0;
  assign rom_ue = 1'b0;
  // synchronous ROM reads (one cycle latency); out-of-range addresses read as zero
  reg [@NB@*@R@*8*@WBL@-1:0] wq; reg [@NB@*@R@*64-1:0] cq; reg [@NB@*24-1:0] rqq;
  always @(posedge clk) begin
    wq  <= (wrom_a < @N_WM@) ? wrom[wrom_a] : 0;
    cq  <= (crom_a < @N_C@) ? crom[crom_a] : 0;
    rqq <= (rq_a < @N_RQ@) ? rqrom[rq_a] : 0;
  end
  assign wrom_q = wq;
  assign crom_q = cq;
  assign rq_q = rqq;
`endif
  genvar gs;
  genvar gq;
`ifdef MASK_ROM_TABLES
  // silicon: one mask-ROM copy of each table per read port, data in the same cycle (hardwire.rom.emit_tables)
  generate for (gs = 0; gs < 8*@R@; gs = gs + 1) begin : sp
    llm_silu_rom u (.clk(clk), .a(silu_a[@SLAW@*gs +: @SLAW@]), .q(silu_q[16*gs +: 16]));
  end endgenerate
  generate for (gq = 0; gq < @R@; gq = gq + 1) begin : rq_ports
    llm_cos_rom uc (.clk(clk), .a(rope_a[@ROAW@*gq +: @ROAW@]), .q(cos_q[64*gq +: 64]));
    llm_sin_rom us (.clk(clk), .a(rope_a[@ROAW@*gq +: @ROAW@]), .q(sin_q[64*gq +: 64]));
  end endgenerate
`else
  generate for (gs = 0; gs < 8*@R@; gs = gs + 1) begin : sp   // 8R read ports (replicated table in silicon)
    assign silu_q[16*gs +: 16] = silurom[silu_a[@SLAW@*gs +: @SLAW@]];
  end endgenerate
  generate for (gq = 0; gq < @R@; gq = gq + 1) begin : rq_ports   // R read ports
    assign cos_q[64*gq +: 64] = cosrom[rope_a[@ROAW@*gq +: @ROAW@]];
    assign sin_q[64*gq +: 64] = sinrom[rope_a[@ROAW@*gq +: @ROAW@]];
  end endgenerate
`endif
`ifdef SRAM_MACROS
  // silicon: KV cache and score buffer on SRAM macros clocked on the falling edge
  // (hardwire.llm.chiptop), which reads like the asynchronous model below
  llm_kvmem u_kc (.clk(clk), .a(kv_a), .we(kv_we), .sl(kv_sl), .d(k_d), .q(k_q));
  generate if (@VFK@) begin : vfk
    assign v_q = k_q;
  end else begin : vcm
    llm_kvmem u_vc (.clk(clk), .a(kv_a), .we(kv_we), .sl(kv_sl), .d(v_d), .q(v_q));
  end endgenerate
  llm_scmem u_sc (.clk(clk), .a(sc_a), .we(sc_we), .d(sc_d), .q(sc_q));
`else
  assign k_q = kc[kv_a];
  assign v_q = @VFK@ ? kc[kv_a] : vc[kv_a];
  assign sc_q = scb[sc_a];
  always @(posedge clk) begin
    if (kv_we) begin
      kc[kv_a][kv_sl*8*@AB@ +: 8*@AB@] <= k_d;
      if (!@VFK@) vc[kv_a][kv_sl*8*@AB@ +: 8*@AB@] <= v_d;
    end
    if (sc_we) scb[sc_a] <= sc_d;
  end
`endif
endmodule

// ---------------------------------------------------------------------- chip = core + memories
module llm_chip #(parameter MEMDIR = "./")(
  input  wire clk, input wire rst_n, input wire start,
  input  wire [@TOKW@-1:0] tok_in, input wire [@POSW@-1:0] pos_in,
  output wire done, output wire [@TOKW@-1:0] tok_out, output wire signed [47:0] best_logit, output wire busy,
  input  wire [@DIM@*@XW@-1:0] x_in,  output wire [@DIM@*@XW@-1:0] x_out,
  input  wire [@DIM@*@AB@-1:0] a_in,  output wire [@DIM@*@AB@-1:0] a_out,
  input  wire signed [47:0] best_in, input wire [@TOKW@-1:0] besti_in,
  output wire rom_ce, output wire rom_ue
);
  wire [@WAW@-1:0] wrom_a; wire [@NB@*@R@*8*@WBL@-1:0] wrom_q; wire [@CAW@-1:0] crom_a; wire [@NB@*@R@*64-1:0] crom_q;
  wire [@RQAW@-1:0] rq_a; wire [@NB@*24-1:0] rq_q;
  wire [@KVAW@-1:0] kv_a; wire kv_we; wire [@KSLW@-1:0] kv_sl; wire [8*@AB@-1:0] k_d, v_d;
  wire [@PPC@*@KVD@*@AB@-1:0] k_q, v_q;
  wire [@SCAW@-1:0] sc_a; wire sc_we; wire [@AP@*@PPC@*32-1:0] sc_d, sc_q;
  wire [@R@*8*@SLAW@-1:0] silu_a; wire [@R@*8*16-1:0] silu_q; wire [@R@*@ROAW@-1:0] rope_a; wire [@R@*4*16-1:0] cos_q, sin_q;
  llm_engine #(.MEMDIR(MEMDIR)) core (.*);
  llm_mems   #(.MEMDIR(MEMDIR)) mems (.*);
endmodule
`default_nettype wire
"""


def engine_params(params) -> dict:
    """every @NAME@ value of the engine template (derived widths included)"""
    dec, off = [], 0
    for name, w in FIELDS:
        dec.append(f"  wire [{w - 1}:0] f_{name} = ins[{off + w - 1}:{off}];\n")
        off += w
    rep = dict(params)
    rep.setdefault("RHS", params["HS"])
    rep.setdefault("VFK", 0)
    rep.setdefault("AOUT", params["lay"]["xf"])
    for k_, v_ in dict(RSIG=0, RNORM=1, NGRP=1, TKG=1, N_RB=1).items():
        rep.setdefault(k_, v_)
    kvw = params.get("KVW") or [params["SEQ"]] * params["NL"]
    kvb = params.get("KVB") or [i * params["SEQ"] // params["PPC"] for i in range(len(kvw))]
    rep.setdefault("KVG", sum(w // params["PPC"] for w in kvw))
    cases = lambda nm, vals: (f"  function [31:0] {nm}(input [7:0] l);\n    case (l)\n"
                              + "".join(f"      {i}: {nm} = {v};\n" for i, v in enumerate(vals))
                              + f"      default: {nm} = {vals[0]};\n    endcase\n  endfunction\n")
    rep["KVFUNCS"] = cases("kvwin", kvw) + cases("kvbase", kvb)
    for nm, v in params["lay"].items():
        rep[f"L_{nm.upper()}"] = v
    bl = lambda n: max(1, (int(n) - 1).bit_length())
    rep.update(WAW=bl(max(params["N_W"], 1)), CAW=bl(params["N_C"]), RQAW=bl(params["N_RQ"]),
               KVAW=bl(rep["KVG"]), SCAW=bl(params["SEQ"] // params["PPC"]),
               SLAW=bl(params["N_SILU"]), ROAW=bl(params["SEQ"] * params.get("RHS", params["HS"]) // 8),
               KSLW=bl(params["KSL"] * params["PPC"]), NBW=bl(params["NB"]), N_WM=max(params["N_W"], 1))
    rep.update(TOKW=max(1, (params["VOCAB"] - 1).bit_length()), POSW=max(1, (params["SEQ"] - 1).bit_length()),
               DECODE="".join(dec))
    for k, v in OP.items():
        rep[f"OP_{k}"] = v
    for k, v in MODE.items():
        rep[f"MODE_{k}"] = v
    return rep


def gen_engine(params) -> str:
    rep = engine_params(params)
    s = TEMPLATE
    for k, v in rep.items():
        if isinstance(v, (int, str)):
            s = s.replace(f"@{k}@", str(v))
    assert "@" not in s.replace("@(", "").replace("@*", ""), [l for l in s.splitlines() if "@" in l and "@(" not in l and "@*" not in l]
    return s
