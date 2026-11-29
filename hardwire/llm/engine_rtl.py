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
  output wire [@WAW@-1:0] wrom_a,  input wire [@NB@*64-1:0] wrom_q,
  output wire [@RQAW@-1:0] rq_a,   input wire [@NB@*24-1:0] rq_q,
  output wire [@KVAW@-1:0] kv_a,   output wire kv_we,  output wire [@KSLW@-1:0] kv_sl,
  output wire [8*@AB@-1:0] k_d,    output wire [8*@AB@-1:0] v_d,
  input  wire [@KVD@*@AB@-1:0] k_q, input wire [@KVD@*@AB@-1:0] v_q,
  output wire [@POSW@-1:0] sc_a,   output wire sc_we, output wire [@AP@*32-1:0] sc_d, input wire [@AP@*32-1:0] sc_q,
  output wire [8*@SLAW@-1:0] silu_a, input wire [8*16-1:0] silu_q,
  output wire [@ROAW@-1:0] rope_a, input wire [4*16-1:0] cos_q, input wire [4*16-1:0] sin_q,
  input  wire        clk,
  input  wire        rst_n,
  input  wire        start,
  input  wire [@TOKW@-1:0] tok_in,
  input  wire [@POSW@-1:0] pos_in,
  output reg         done,
  output reg  [@TOKW@-1:0] tok_out,
  output reg  signed [47:0] best_logit,
  output wire        busy
);
  localparam AB = @AB@, XW = @XW@, DIM = @DIM@, KVD = @KVD@, NH = @NH@, NKVH = @NKVH@, KVMUL = @KVMUL@;
  localparam HS = @HS@, HW = @HW@, SEQ = @SEQ@, RL = @RL@, MANT = @MANT@, NT = @NT@, ROPE_F = @ROPE_F@, UF = @UF@;
  localparam RECF = @RECF@, DIVM = @DIVM@, DIVS = @DIVS@, EPS = @EPS@, SLSH = @SLSH@, AOFF = @AOFF@;
  localparam IW = @IW@, NB = @NB@, AP = @AP@, NPASS = @NPASS@, KSL = @KSL@, WPC = @WPC@;

  // ------------------------------------------------------------------ small read-only memories
  reg [IW-1:0]   prog  [0:@N_PROG@-1];
  reg [8*16-1:0] ncrom [0:@N_NC@/8-1];       // norm gains, 8 per word
  reg [24:0]     rsqrom [0:(1<<MANT)-1];
  reg [15:0]     exprom [0:(1<<UF)-1];
  initial begin
    $readmemh({MEMDIR, "prog.hex"}, prog);
    $readmemh({MEMDIR, "nc.hex"}, ncrom);
    $readmemh({MEMDIR, "rsq.hex"}, rsqrom);
    $readmemh({MEMDIR, "exp2.hex"}, exprom);
  end

  // ------------------------------------------------------------------ RAMs
  reg [8*XW-1:0] xrow [0:DIM/8-1];             // residual stream, 8 values per row
  localparam NROW = @N_ACT@ / 8;
  reg [8*AB-1:0] actm [0:NROW-1];
  integer ii;
  initial for (ii = 0; ii < NROW; ii = ii + 1) actm[ii] = 0;   // padding lanes read as zero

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
             S_AQ = 16;
  reg [4:0] st;
  assign busy = (st != S_IDLE);
  reg [@TOKW@-1:0] tok;
  reg [@POSW@-1:0] pos;
  reg [15:0] i;            // element / row-group counter
  reg [11:0] wi;           // word counter inside a row
  reg [3:0]  w;            // word inside a head
  reg [7:0]  hp;           // attention pass (AP heads each)
  reg [@POSW@:0] t;        // attention position
  reg signed [47:0] acc [0:NB-1];
  reg [47:0] ss;
  reg [24:0] r;
  reg signed [AB-1:0] qreg [0:AP*HS-1];
  reg signed [31:0] sacc [0:AP-1];
  reg signed [31:0] smax [0:AP-1];
  reg [31:0] esum [0:AP-1];
  reg signed [47:0] num [0:AP*HS-1];
  reg [31:0] dq [0:AP-1];
  reg [31:0] drem [0:AP-1];
  reg [5:0]  dcnt;
  reg signed [47:0] best;
  reg [@TOKW@-1:0] besti;
  integer k, a, b;

  // ---------------- activation row-read ports (A: matvec / q / k / rope / h1, B: v / h3)
  reg [15:0] rowa_a, rowb_a;
  always @* begin
    case (st)
      S_MV:    rowa_a = (f_a >> 3) + wi;
      S_AQ:    rowa_a = (f_a >> 3) + hp * (AP * HW) + i;
      S_KV:    rowa_a = (f_a >> 3) + i;
      S_ROPE:  rowa_a = (f_a >> 3) + i;
      S_SILU:  rowa_a = (f_a >> 3) + i;
      default: rowa_a = 0;
    endcase
    rowb_a = (f_c >> 3) + i;
  end
  wire [8*AB-1:0] rowa = actm[rowa_a];
  wire [8*AB-1:0] rowb = actm[rowb_a];

  // ---------------- matvec datapath: NB banks x 8 lanes, all reading the same activation word
  assign wrom_a = (st == S_EMB) ? (f_w + (tok / NB) * f_cw + i) : (f_w + i * f_cw + wi);
  assign rq_a = (st == S_EMB) ? (f_rq + tok / NB) : (f_rq + i);
  wire signed [63:0] bfin [0:NB-1];
  wire signed [63:0] bprod [0:NB-1];
  wire signed [63:0] bq [0:NB-1];
  genvar gb;
  generate for (gb = 0; gb < NB; gb = gb + 1) begin : bank
    reg signed [31:0] s;
    integer kk;
    always @* begin
      s = 0;
      for (kk = 0; kk < 8; kk = kk + 1)
        s = s + $signed(wrom_q[gb*64 + 8*kk +: 8]) * lane(rowa, kk);
    end
    wire [23:0] rw = rq_q[gb*24 +: 24];
    assign bfin[gb] = acc[gb] + s;
    assign bprod[gb] = bfin[gb] * $signed({1'b0, rw[16:0]});
    assign bq[gb] = (bprod[gb] + ((rw[23:17] == 0) ? 64'sd0 : (64'sd1 <<< (rw[23:17] - 1)))) >>> rw[23:17];
  end endgenerate

  // ---------------- embedding (row tok lives in bank tok % NB)
  wire [@NBW@-1:0] ebank = tok % NB;
  wire [63:0] eword = wrom_q[ebank*64 +: 64];
  wire [23:0] erq = rq_q[ebank*24 +: 24];
  wire [8*XW-1:0] emb_row;
  // ---------------- rmsnorm (8 lanes)
  wire [8*XW-1:0] xr = xrow[i];
  wire [8*16-1:0] ncw = ncrom[(f_c >> 3) + i];
  wire [8*AB-1:0] norm_row;
  reg signed [47:0] sq8;
  // ---------------- silu * h3 (8 lanes)
  wire [8*AB-1:0] silu_row;
  // ---------------- rope (4 pairs)
  wire [8*AB-1:0] rope_row;
  genvar gl;
  generate for (gl = 0; gl < 8; gl = gl + 1) begin : vl
    // embedding lane
    wire signed [7:0] ev8 = eword[8*gl +: 8];
    wire signed [63:0] ep = ev8 * $signed({1'b0, erq[16:0]});
    wire signed [63:0] eq = (ep + ((erq[23:17] == 0) ? 64'sd0 : (64'sd1 <<< (erq[23:17] - 1)))) >>> erq[23:17];
    assign emb_row[XW*gl +: XW] = satxw(eq);
    // norm lane
    wire signed [XW-1:0] x = xr[XW*gl +: XW];
    wire signed [63:0] tn = ($signed({{(64-XW){x[XW-1]}}, x}) * $signed({39'd0, r})) >>> (RL - NT);
    wire signed [15:0] cn = ncw[16*gl +: 16];
    wire signed [63:0] yn = (tn * cn + (64'sd1 <<< (f_S - 1))) >>> f_S;
    assign norm_row[AB*gl +: AB] = satab(yn);
    // silu lane
    wire signed [AB-1:0] h1 = rowa[AB*gl +: AB];
    wire signed [AB-1:0] h3 = rowb[AB*gl +: AB];
    wire signed [17:0] sx = (h1 >>> SLSH) + AOFF;
    assign silu_a[@SLAW@*gl +: @SLAW@] = f_lut + sx[15:0];
    wire signed [15:0] sl = silu_q[16*gl +: 16];
    wire signed [63:0] hp_ = sl * h3 * $signed({1'b0, f_M});
    wire signed [63:0] hq = (hp_ + ((f_S == 0) ? 64'sd0 : (64'sd1 <<< (f_S - 1)))) >>> f_S;
    assign silu_row[AB*gl +: AB] = satab(hq);
  end endgenerate
  generate for (gl = 0; gl < 4; gl = gl + 1) begin : rp
    wire signed [AB-1:0] ra = rowa[AB*(2*gl) +: AB];
    wire signed [AB-1:0] rb = rowa[AB*(2*gl+1) +: AB];
    wire signed [15:0] rc = cos_q[16*gl +: 16];
    wire signed [15:0] rs = sin_q[16*gl +: 16];
    wire signed [63:0] r0 = (ra * rc - rb * rs + (64'sd1 <<< (ROPE_F - 1))) >>> ROPE_F;
    wire signed [63:0] r1 = (ra * rs + rb * rc + (64'sd1 <<< (ROPE_F - 1))) >>> ROPE_F;
    assign rope_row[AB*(2*gl) +: AB] = satab(r0);
    assign rope_row[AB*(2*gl+1) +: AB] = satab(r1);
  end endgenerate
  integer kq;
  always @* begin
    sq8 = 0;
    for (kq = 0; kq < 8; kq = kq + 1) sq8 = sq8 + xl(xr, kq) * xl(xr, kq);
  end

  // ---------------- rmsnorm: 1/sqrt from the sum of squares
  wire [63:0] mean = ((ss * DIVM) >> DIVS) + EPS;
  wire [63:0] mean1 = (mean == 0) ? 64'd1 : mean;
  wire [6:0]  nb = bitlen(mean1);
  wire [6:0]  e0 = (nb > MANT) ? (nb - MANT) : 7'd0;
  wire [6:0]  ee = e0 + {6'd0, e0[0]};
  wire [63:0] mm = mean1 >> ee;
  wire [24:0] rnew = rsqrom[mm[MANT-1:0]] >> (ee >> 1);
  // rope table word: 4 consecutive frequencies of this row
  assign rope_a = pos * (HS/8) + ((i*8) % HS) / 8;

  // ---------------- KV cache: one word per (layer, position) with all KV heads, written per 8-lane slice
  assign kv_a = (st == S_KV) ? (f_l * SEQ + pos) : (f_l * SEQ + t);
  assign kv_we = (st == S_KV);
  assign kv_sl = i;
  assign k_d = rowa;
  assign v_d = rowb;

  // ---------------- attention: AP heads in parallel
  wire signed [31:0] scnew [0:AP-1];
  wire [15:0] ev [0:AP-1];
  wire [WPC*8*AB-1:0] vword [0:AP-1];       // WPC words of V per head per cycle
  genvar ga;
  generate for (ga = 0; ga < AP; ga = ga + 1) begin : head
    wire [7:0] hh = hp * AP + ga;
    wire [7:0] kvh = hh / KVMUL;
    wire [15:0] slot = kvh * HW + w;
    wire [WPC*8*AB-1:0] kword = k_q[slot*8*AB +: WPC*8*AB];
    assign vword[ga] = v_q[slot*8*AB +: WPC*8*AB];
    reg signed [31:0] part;
    integer kk;
    always @* begin
      part = 0;
      for (kk = 0; kk < 8*WPC; kk = kk + 1)
        part = part + qreg[ga*HS + w*8 + kk] * $signed(kword[AB*kk +: AB]);
    end
    assign scnew[ga] = sacc[ga] + part;
    assign sc_d[ga*32 +: 32] = scnew[ga];
    wire signed [31:0] dsc = smax[ga] - $signed(sc_q[ga*32 +: 32]);
    wire [63:0] uu = ($signed({32'd0, dsc}) * $signed({1'b0, f_M})) >>> f_S;
    wire [63:0] ip = uu >> UF;
    assign ev[ga] = (ip >= 16) ? 16'd0 : (exprom[uu[UF-1:0]] >> ip[4:0]);
  end endgenerate
  assign sc_a = t;
  assign sc_we = (st == S_A1) && (w + WPC >= HW);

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
          case (f_op)
            @OP_EMBED@:   st <= S_EMB;
            @OP_NORM@:    st <= S_N1;
            @OP_MATVEC@:  begin st <= S_MV; best <= -48'sd1 <<< 46; besti <= 0; end
            @OP_ROPE@:    st <= S_ROPE;
            @OP_KVSTORE@: st <= S_KV;
            @OP_ATTN@:    begin st <= S_AQ; for (a = 0; a < AP; a = a + 1) smax[a] <= -32'sd2147483647; end
            @OP_SILU@:    st <= S_SILU;
            default:      st <= S_DONE;
          endcase
        end
        S_EMB: begin
          xrow[i] <= emb_row;
          if (i == f_n / 8 - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_N1: begin
          ss <= ss + sq8;
          if (i == DIM / 8 - 1) st <= S_N2; else i <= i + 1;
        end
        S_N2: begin r <= rnew; i <= 0; st <= S_N3; end
        S_N3: begin
          actm[(f_b >> 3) + i] <= norm_row;
          if (i == f_n / 8 - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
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
                case (f_mode)
                  @MODE_ACT@:    actm[(f_b + rr) >> 3][AB*(rr & 7) +: AB] <= satab(bq[b]);
                  @MODE_RESADD@: xrow[rr >> 3][XW*(rr & 7) +: XW] <= satxw(xl(xrow[rr >> 3], rr & 7) + bq[b]);
                  default: if (bprod[b] > tb) begin tb = bprod[b]; ti = rr; end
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
          if (f_mode == @MODE_LOGITS@) begin tok_out <= besti; best_logit <= best; end
          pc <= pc + 1; st <= S_FETCH;
        end
        S_ROPE: begin
          actm[(f_a >> 3) + i] <= rope_row;
          if (i*8 + 8 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_KV: begin
          if (i == KSL - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        // load q of this pass's AP heads into registers
        S_AQ: begin
          for (k = 0; k < 8; k = k + 1) qreg[i*8 + k] <= lane(rowa, k);
          if (i == AP*HW - 1) begin
            i <= 0; t <= 0; w <= 0; st <= S_A1;
            for (a = 0; a < AP; a = a + 1) sacc[a] <= 0;
          end else i <= i + 1;
        end
        // pass 1: scores + running max (HW words per position)
        S_A1: begin
          for (a = 0; a < AP; a = a + 1) begin
            if (w + WPC >= HW) begin
              if (scnew[a] > smax[a]) smax[a] <= scnew[a];
              sacc[a] <= 0;
            end else sacc[a] <= scnew[a];
          end
          if (w + WPC >= HW) begin
            w <= 0;
            if (t == pos) begin
              t <= 0; st <= S_A2;
              for (a = 0; a < AP; a = a + 1) esum[a] <= 0;
              for (k = 0; k < AP*HS; k = k + 1) num[k] <= 0;
            end else t <= t + 1;
          end else w <= w + WPC;
        end
        // pass 2: exp, sum, weighted V
        S_A2: begin
          for (a = 0; a < AP; a = a + 1) begin
            if (w == 0) esum[a] <= esum[a] + ev[a];
            for (k = 0; k < 8*WPC; k = k + 1)
              num[a*HS + w*8 + k] <= num[a*HS + w*8 + k] + $signed({1'b0, ev[a]}) * $signed(vword[a][AB*k +: AB]);
          end
          if (w + WPC >= HW) begin
            w <= 0;
            if (t == pos) begin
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
        S_A4: begin : a4b
          reg signed [63:0] ao;
          reg [31:0] dsel, el;
          reg [8*AB-1:0] orow;
          for (k = 0; k < 8; k = k + 1) begin
            el = i * 8 + k;
            dsel = dq[el / HS];
            ao = num[el];
            ao = ao * $signed({1'b0, dsel[16:0]});
            ao = (ao + (64'sd1 <<< (RECF - 1))) >>> RECF;
            orow[AB*k +: AB] = satab(ao);
          end
          actm[(f_b >> 3) + hp * (AP * HS / 8) + i] <= orow;
          if (i == AP*HS/8 - 1) begin
            i <= 0;
            if (hp == NPASS - 1) begin pc <= pc + 1; st <= S_FETCH; end
            else begin
              hp <= hp + 1; st <= S_AQ;
              for (a = 0; a < AP; a = a + 1) smax[a] <= -32'sd2147483647;
            end
          end else i <= i + 1;
        end
        S_SILU: begin
          actm[(f_b >> 3) + i] <= silu_row;
          if (i*8 + 8 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_DONE: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

// ---------------------------------------------------------------------- memories
// Behavioural models. In silicon: wrom/rq/silu/rope = mask ROM, kv/score = SRAM macros.
module llm_mems #(parameter MEMDIR = "./")(
  input  wire clk,
  input  wire [@WAW@-1:0] wrom_a, output wire [@NB@*64-1:0] wrom_q,
  input  wire [@RQAW@-1:0] rq_a,  output wire [@NB@*24-1:0] rq_q,
  input  wire [@KVAW@-1:0] kv_a,  input wire kv_we, input wire [@KSLW@-1:0] kv_sl,
  input  wire [8*@AB@-1:0] k_d,   input wire [8*@AB@-1:0] v_d,
  output wire [@KVD@*@AB@-1:0] k_q, output wire [@KVD@*@AB@-1:0] v_q,
  input  wire [@POSW@-1:0] sc_a,  input wire sc_we, input wire [@AP@*32-1:0] sc_d, output wire [@AP@*32-1:0] sc_q,
  input  wire [8*@SLAW@-1:0] silu_a, output wire [8*16-1:0] silu_q,
  input  wire [@ROAW@-1:0] rope_a, output wire [4*16-1:0] cos_q, output wire [4*16-1:0] sin_q
);
  reg [@NB@*64-1:0] wrom [0:@N_W@-1];
  reg [@NB@*24-1:0] rqrom [0:@N_RQ@-1];
  reg [15:0] silurom [0:@N_SILU@-1];
  reg [4*16-1:0] cosrom [0:@SEQ@*@HS@/8-1];
  reg [4*16-1:0] sinrom [0:@SEQ@*@HS@/8-1];
  reg [@KVD@*@AB@-1:0] kc [0:@NL@*@SEQ@-1];
  reg [@KVD@*@AB@-1:0] vc [0:@NL@*@SEQ@-1];
  reg [@AP@*32-1:0] scb [0:@SEQ@-1];
  initial begin
    $readmemh({MEMDIR, "wrom.hex"}, wrom);
    $readmemh({MEMDIR, "rq.hex"}, rqrom);
    $readmemh({MEMDIR, "silu.hex"}, silurom);
    $readmemh({MEMDIR, "cos.hex"}, cosrom);
    $readmemh({MEMDIR, "sin.hex"}, sinrom);
  end
  assign wrom_q = wrom[wrom_a];
  assign rq_q = rqrom[rq_a];
  genvar gs;
  generate for (gs = 0; gs < 8; gs = gs + 1) begin : sp   // 8 read ports (replicated table in silicon)
    assign silu_q[16*gs +: 16] = silurom[silu_a[@SLAW@*gs +: @SLAW@]];
  end endgenerate
  assign cos_q = cosrom[rope_a];
  assign sin_q = sinrom[rope_a];
  assign k_q = kc[kv_a];
  assign v_q = vc[kv_a];
  assign sc_q = scb[sc_a];
  always @(posedge clk) begin
    if (kv_we) begin
      kc[kv_a][kv_sl*8*@AB@ +: 8*@AB@] <= k_d;
      vc[kv_a][kv_sl*8*@AB@ +: 8*@AB@] <= v_d;
    end
    if (sc_we) scb[sc_a] <= sc_d;
  end
endmodule

// ---------------------------------------------------------------------- chip = core + memories
module llm_chip #(parameter MEMDIR = "./")(
  input  wire clk, input wire rst_n, input wire start,
  input  wire [@TOKW@-1:0] tok_in, input wire [@POSW@-1:0] pos_in,
  output wire done, output wire [@TOKW@-1:0] tok_out, output wire signed [47:0] best_logit, output wire busy
);
  wire [@WAW@-1:0] wrom_a; wire [@NB@*64-1:0] wrom_q; wire [@RQAW@-1:0] rq_a; wire [@NB@*24-1:0] rq_q;
  wire [@KVAW@-1:0] kv_a; wire kv_we; wire [@KSLW@-1:0] kv_sl; wire [8*@AB@-1:0] k_d, v_d;
  wire [@KVD@*@AB@-1:0] k_q, v_q;
  wire [@POSW@-1:0] sc_a; wire sc_we; wire [@AP@*32-1:0] sc_d, sc_q;
  wire [8*@SLAW@-1:0] silu_a; wire [8*16-1:0] silu_q; wire [@ROAW@-1:0] rope_a; wire [4*16-1:0] cos_q, sin_q;
  llm_engine #(.MEMDIR(MEMDIR)) core (.*);
  llm_mems   #(.MEMDIR(MEMDIR)) mems (.*);
endmodule
`default_nettype wire
"""


def gen_engine(params) -> str:
    dec, off = [], 0
    for name, w in FIELDS:
        dec.append(f"  wire [{w - 1}:0] f_{name} = ins[{off + w - 1}:{off}];\n")
        off += w
    rep = dict(params)
    for nm, v in params["lay"].items():
        rep[f"L_{nm.upper()}"] = v
    bl = lambda n: max(1, (int(n) - 1).bit_length())
    rep.update(WAW=bl(params["N_W"]), RQAW=bl(params["N_RQ"]), KVAW=bl(params["NL"] * params["SEQ"]),
               SLAW=bl(params["N_SILU"]), ROAW=bl(params["SEQ"] * params["HS"] // 8),
               KSLW=bl(params["KSL"]), NBW=bl(params["NB"]))
    rep.update(TOKW=max(1, (params["VOCAB"] - 1).bit_length()), POSW=max(1, (params["SEQ"] - 1).bit_length()),
               DECODE="".join(dec))
    for k, v in OP.items():
        rep[f"OP_{k}"] = v
    for k, v in MODE.items():
        rep[f"MODE_{k}"] = v
    s = TEMPLATE
    for k, v in rep.items():
        if isinstance(v, (int, str)):
            s = s.replace(f"@{k}@", str(v))
    assert "@" not in s.replace("@(", "").replace("@*", ""), [l for l in s.splitlines() if "@" in l and "@(" not in l and "@*" not in l]
    return s
