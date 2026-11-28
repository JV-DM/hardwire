"""Verilog for the hardwired LLM engine.

One token per `start` pulse:  tok_in, pos_in  ->  ... ->  done, tok_out (greedy argmax).

ROMs (weights, requant constants, norm constants, LUTs, program) are
initialised with $readmemh: in silicon these are mask ROMs, fixed at
manufacture.  RAMs: residual (DIM x XW), activations (N_ACT x AB),
K/V caches (NL*SEQ*NKVH words of 8 x AB), score buffer (SEQ x 32).

Memories use combinational reads in this model (one access per cycle per
port); a macro-based implementation adds one pipeline stage per read.
"""
from __future__ import annotations

from .compiler import FIELDS, MODE, OP, P_LANES

TEMPLATE = r"""
// hardwire LLM engine - generated, do not edit
`default_nettype none
module llm_engine #(parameter MEMDIR = "./")(
  // ---- big memories live outside the core (mask ROM / SRAM macros) ----
  output wire [@WAW@-1:0] wrom_a,  input wire [63:0] wrom_q,
  output wire [@RQAW@-1:0] rq_a,   input wire [23:0] rq_q,
  output wire [@KVAW@-1:0] kv_a,   output wire kv_we,
  output wire [8*@AB@-1:0] k_d,    output wire [8*@AB@-1:0] v_d,
  input  wire [8*@AB@-1:0] k_q,    input  wire [8*@AB@-1:0] v_q,
  output wire [@POSW@-1:0] sc_a,   output wire sc_we, output wire [31:0] sc_d, input wire [31:0] sc_q,
  output wire [@SLAW@-1:0] silu_a, input wire [15:0] silu_q,
  output wire [@ROAW@-1:0] rope_a, input wire [15:0] cos_q, input wire [15:0] sin_q,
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
  localparam HS = 8, SEQ = @SEQ@, RL = @RL@, MANT = @MANT@, NT = @NT@, ROPE_F = @ROPE_F@, UF = @UF@;
  localparam RECF = @RECF@, DIVM = @DIVM@, DIVS = @DIVS@, EPS = @EPS@, SLSH = @SLSH@, AOFF = @AOFF@;
  localparam IW = @IW@;

  // ------------------------------------------------------------------ read-only memories (mask ROM)
  reg [IW-1:0]   prog  [0:@N_PROG@-1];
  reg [15:0]     ncrom [0:@N_NC@-1];
  reg [24:0]     rsqrom [0:(1<<MANT)-1];
  reg [15:0]     exprom [0:(1<<UF)-1];
  initial begin
    $readmemh({MEMDIR, "prog.hex"}, prog);
    $readmemh({MEMDIR, "nc.hex"}, ncrom);
    $readmemh({MEMDIR, "rsq.hex"}, rsqrom);
    $readmemh({MEMDIR, "exp2.hex"}, exprom);
  end

  // ------------------------------------------------------------------ RAMs
  reg signed [XW-1:0] xres [0:DIM-1];
  // activation scratch: rows of 8 lanes (2 row-read ports, 1 lane-masked write port)
  localparam NROW = @N_ACT@ / 8;
  reg [8*AB-1:0] actm [0:NROW-1];
  integer ii;
  initial for (ii = 0; ii < NROW; ii = ii + 1) actm[ii] = 0;   // padding lanes read as zero

  // ------------------------------------------------------------------ instruction decode
  reg [7:0] pc;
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

  // ------------------------------------------------------------------ state
  localparam S_IDLE = 0, S_FETCH = 1, S_EMB = 2, S_N1 = 3, S_N2 = 4, S_N3 = 5, S_MV = 6, S_MVF = 7,
             S_ROPE = 8, S_KV = 9, S_A1 = 10, S_A2 = 11, S_DIV = 12, S_A4 = 13, S_SILU = 14, S_DONE = 15;
  reg [4:0] st;
  assign busy = (st != S_IDLE);
  reg [@TOKW@-1:0] tok;
  reg [@POSW@-1:0] pos;
  reg [15:0] i;            // element / row counter
  reg [7:0]  wi;           // word counter inside a row
  reg [3:0]  h;            // head
  reg [@POSW@:0] t;        // attention position
  reg signed [47:0] acc;
  reg [47:0] ss;
  reg [24:0] r;
  reg signed [31:0] smax;
  reg [31:0] esum;
  reg signed [47:0] num [0:7];
  reg [31:0] dq, drem;     // divider quotient / remainder
  reg [5:0]  dcnt;
  reg [16:0] rec;
  reg signed [47:0] best;
  reg [@TOKW@-1:0] besti;
  integer k;

  // ---------------- activation row-read ports
  reg [15:0] rowa_a, rowb_a;
  always @* begin
    case (st)
      S_MV:    rowa_a = (f_a >> 3) + wi;
      S_A1:    rowa_a = (f_a >> 3) + h;
      S_KV:    rowa_a = (f_a >> 3) + i;
      S_ROPE:  rowa_a = (f_a + 2*i) >> 3;
      S_SILU:  rowa_a = (f_a + i) >> 3;
      default: rowa_a = 0;
    endcase
    rowb_a = (st == S_KV) ? ((f_c >> 3) + i) : ((f_c + i) >> 3);
  end
  wire [8*AB-1:0] rowa = actm[rowa_a];
  wire [8*AB-1:0] rowb = actm[rowb_a];
  function signed [AB-1:0] lane(input [8*AB-1:0] row, input [2:0] k);
    lane = row[AB*k +: AB];
  endfunction

  // ---------------- matvec datapath: 8 lanes
  assign wrom_a = (st == S_EMB) ? (f_w + tok * f_cw + (i >> 3)) : (f_w + i * f_cw + wi);
  wire [63:0] wword = wrom_q;
  reg signed [31:0] lanesum;
  always @* begin
    lanesum = 0;
    for (k = 0; k < 8; k = k + 1)
      lanesum = lanesum + $signed(wword[8*k +: 8]) * lane(rowa, k);
  end
  assign rq_a = (st == S_EMB) ? (f_rq + tok) : (f_rq + i);
  wire [23:0] rqw = rq_q;
  wire [16:0] rqM = rqw[16:0];
  wire [6:0]  rqS = rqw[23:17];
  wire signed [63:0] acc_fin = acc + lanesum;
  wire signed [63:0] mvprod = acc_fin * $signed({1'b0, rqM});
  wire signed [63:0] mvq = (mvprod + ((rqS == 0) ? 64'sd0 : (64'sd1 <<< (rqS - 1)))) >>> rqS;

  // ---------------- embedding
  wire [63:0] eword = wrom_q;
  wire signed [7:0] eval_ = eword[8*(i & 7) +: 8];
  wire [23:0] erq = rq_q;
  wire signed [63:0] eprod = eval_ * $signed({1'b0, erq[16:0]});
  wire signed [63:0] emb_v = (eprod + ((erq[23:17] == 0) ? 64'sd0 : (64'sd1 <<< (erq[23:17] - 1)))) >>> erq[23:17];

  // ---------------- rmsnorm
  wire signed [XW-1:0] xi = xres[i];
  wire signed [47:0] xsq = xi * xi;                 // signed square, then added as a positive value
  wire [63:0] mean = ((ss * DIVM) >> DIVS) + EPS;
  wire [63:0] mean1 = (mean == 0) ? 64'd1 : mean;
  wire [6:0]  nb = bitlen(mean1);
  wire [6:0]  e0 = (nb > MANT) ? (nb - MANT) : 7'd0;
  wire [6:0]  ee = e0 + {6'd0, e0[0]};
  wire [63:0] mm = mean1 >> ee;
  wire [24:0] rnew = rsqrom[mm[MANT-1:0]] >> (ee >> 1);
  wire signed [63:0] tnorm = ($signed({{(64-XW){xi[XW-1]}}, xi}) * $signed({39'd0, r})) >>> (RL - NT);
  wire signed [15:0] cnorm = ncrom[f_c + i];
  wire signed [63:0] ynorm = (tnorm * cnorm + (64'sd1 <<< (f_S - 1))) >>> f_S;

  // ---------------- rope
  assign rope_a = pos * (HS/2) + ((2*i) % HS) / 2;
  wire signed [15:0] rc = cos_q;
  wire signed [15:0] rs = sin_q;
  wire signed [AB-1:0] ra = lane(rowa, (2*i) & 7);
  wire signed [AB-1:0] rb = lane(rowa, (2*i + 1) & 7);
  wire signed [63:0] ro0 = (ra * rc - rb * rs + (64'sd1 <<< (ROPE_F - 1))) >>> ROPE_F;
  wire signed [63:0] ro1 = (ra * rs + rb * rc + (64'sd1 <<< (ROPE_F - 1))) >>> ROPE_F;

  // ---------------- attention
  wire [31:0] kvbase = (f_l * SEQ) * NKVH;
  wire [3:0]  kvh = h / KVMUL;
  assign kv_a = (st == S_KV) ? (kvbase + pos * NKVH + i) : (kvbase + t * NKVH + kvh);
  assign kv_we = (st == S_KV);
  genvar gk;
  generate for (gk = 0; gk < 8; gk = gk + 1) begin : kvd
    assign k_d[AB*gk +: AB] = rowa[AB*gk +: AB];
    assign v_d[AB*gk +: AB] = rowb[AB*gk +: AB];
  end endgenerate
  wire [8*AB-1:0] kword = k_q;
  wire [8*AB-1:0] vword = v_q;
  reg signed [31:0] score;
  always @* begin
    score = 0;
    for (k = 0; k < 8; k = k + 1)
      score = score + lane(rowa, k) * $signed(kword[AB*k +: AB]);
  end
  assign sc_a = t; assign sc_we = (st == S_A1); assign sc_d = score;
  wire signed [31:0] dsc = smax - $signed(sc_q);
  wire [63:0] uu = ($signed({32'd0, dsc}) * $signed({1'b0, f_M})) >>> f_S;
  wire [63:0] ip = uu >> UF;
  wire [15:0] ev = (ip >= 16) ? 16'd0 : (exprom[uu[UF-1:0]] >> ip[4:0]);

  // ---------------- silu * h3
  wire signed [AB-1:0] h1v = lane(rowa, i & 7);
  wire signed [AB-1:0] h3v = lane(rowb, i & 7);
  wire signed [17:0] sidx = (h1v >>> SLSH) + AOFF;          // signed arithmetic, then non-negative
  assign silu_a = f_lut + sidx[15:0];
  wire signed [15:0] slv = silu_q;
  wire signed [63:0] hbp = slv * h3v * $signed({1'b0, f_M});
  wire signed [63:0] hbq = (hbp + ((f_S == 0) ? 64'sd0 : (64'sd1 <<< (f_S - 1)))) >>> f_S;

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
          $display("TRACE pc=%0d op=%0d x0=%0d x1=%0d x63=%0d a0=%0d a1=%0d aq0=%0d ak0=%0d av0=%0d att0=%0d h1=%0d hb0=%0d xf0=%0d",
            pc, f_op, xres[0], xres[1], xres[63], lane(actm[@L_XB@/8], 0), lane(actm[@L_XB@/8], 1), lane(actm[@L_Q@/8], 0), lane(actm[@L_K@/8], 0), lane(actm[@L_V@/8], 0), lane(actm[@L_ATT@/8], 0),
            lane(actm[@L_H1@/8], 0), lane(actm[@L_HB@/8], 0), lane(actm[@L_XF@/8], 0));
`endif
          i <= 0; wi <= 0; acc <= 0; ss <= 0; h <= 0; t <= 0;
          case (f_op)
            @OP_EMBED@:   st <= S_EMB;
            @OP_NORM@:    st <= S_N1;
            @OP_MATVEC@:  begin st <= S_MV; best <= -48'sd1 <<< 46; besti <= 0; end
            @OP_ROPE@:    st <= S_ROPE;
            @OP_KVSTORE@: st <= S_KV;
            @OP_ATTN@:    begin st <= S_A1; smax <= -32'sd2147483647; end
            @OP_SILU@:    st <= S_SILU;
            default:      st <= S_DONE;
          endcase
        end
        // x = emb[tok] * ME >> SE
        S_EMB: begin
          xres[i] <= satxw(emb_v);
          if (i == f_n - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        // rmsnorm: sum of squares
        S_N1: begin
          ss <= ss + xsq;
          if (i == DIM - 1) st <= S_N2; else i <= i + 1;
        end
        S_N2: begin r <= rnew; i <= 0; st <= S_N3; end
        S_N3: begin
          actm[(f_b + i) >> 3][AB*(i & 7) +: AB] <= satab(ynorm);
          if (i == f_n - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        // matvec: rows x words
        S_MV: begin
          if (wi == f_cw - 1) begin
            wi <= 0; acc <= 0;
            case (f_mode)
              @MODE_ACT@:    actm[(f_b + i) >> 3][AB*(i & 7) +: AB] <= satab(mvq);
              @MODE_RESADD@: xres[i] <= satxw(xres[i] + mvq);
              default: if (mvprod > best) begin best <= mvprod; besti <= i; end
            endcase
            if (i == f_n - 1) st <= S_MVF; else i <= i + 1;
          end else begin
            acc <= acc_fin; wi <= wi + 1;
          end
        end
        S_MVF: begin
          if (f_mode == @MODE_LOGITS@) begin tok_out <= besti; best_logit <= best; end
          pc <= pc + 1; st <= S_FETCH;
        end
        S_ROPE: begin
          actm[(f_a + 2*i) >> 3][AB*((2*i) & 7) +: AB]     <= satab(ro0);
          actm[(f_a + 2*i) >> 3][AB*((2*i + 1) & 7) +: AB] <= satab(ro1);
          if (2*i + 2 >= f_n) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        S_KV: begin
          if (i == NKVH - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
        end
        // attention pass 1: scores + max
        S_A1: begin
          if (score > smax) smax <= score;
          if (t == pos) begin
            t <= 0; esum <= 0; st <= S_A2;
            for (k = 0; k < 8; k = k + 1) num[k] <= 0;
          end else t <= t + 1;
        end
        // pass 2: exp, sum, weighted V
        S_A2: begin
          esum <= esum + ev;
          for (k = 0; k < 8; k = k + 1) num[k] <= num[k] + $signed({1'b0, ev}) * $signed(vword[AB*k +: AB]);
          if (t == pos) begin
            st <= S_DIV; dq <= 0; drem <= 0; dcnt <= 31;
          end else t <= t + 1;
        end
        // rec = 2^RECF / esum  (restoring division, one bit per cycle)
        S_DIV: begin : divb
          reg [32:0] trial;
          reg [31:0] remx;
          remx = {drem[30:0], (dcnt == RECF) ? 1'b1 : 1'b0};
          trial = {1'b0, remx} - {1'b0, esum};
          if (!trial[32]) begin drem <= trial[31:0]; dq <= {dq[30:0], 1'b1}; end
          else begin drem <= remx; dq <= {dq[30:0], 1'b0}; end
          if (dcnt == 0) begin st <= S_A4; i <= 0; end else dcnt <= dcnt - 1;
        end
        S_A4: begin : a4b
          reg signed [63:0] ao;
          ao = num[i[2:0]];
          ao = ao * $signed({1'b0, dq[16:0]});
          ao = (ao + (64'sd1 <<< (RECF - 1))) >>> RECF;
          actm[(f_b >> 3) + h][AB*i[2:0] +: AB] <= satab(ao);
          if (i[2:0] != 7) i <= i + 1;
          else begin
            i <= 0;
            if (h == NH - 1) begin pc <= pc + 1; st <= S_FETCH; end
            else begin h <= h + 1; t <= 0; smax <= -32'sd2147483647; st <= S_A1; end
          end
        end
        S_SILU: begin
          actm[(f_b + i) >> 3][AB*(i & 7) +: AB] <= satab(hbq);
          if (i == f_n - 1) begin pc <= pc + 1; st <= S_FETCH; end else i <= i + 1;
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
  input  wire [@WAW@-1:0] wrom_a, output wire [63:0] wrom_q,
  input  wire [@RQAW@-1:0] rq_a,  output wire [23:0] rq_q,
  input  wire [@KVAW@-1:0] kv_a,  input wire kv_we,
  input  wire [8*@AB@-1:0] k_d,   input wire [8*@AB@-1:0] v_d,
  output wire [8*@AB@-1:0] k_q,   output wire [8*@AB@-1:0] v_q,
  input  wire [@POSW@-1:0] sc_a,  input wire sc_we, input wire [31:0] sc_d, output wire [31:0] sc_q,
  input  wire [@SLAW@-1:0] silu_a, output wire [15:0] silu_q,
  input  wire [@ROAW@-1:0] rope_a, output wire [15:0] cos_q, output wire [15:0] sin_q
);
  reg [63:0] wrom [0:@N_W@-1];
  reg [23:0] rqrom [0:@N_RQ@-1];
  reg [15:0] silurom [0:@N_SILU@-1];
  reg [15:0] cosrom [0:@SEQ@*4-1];
  reg [15:0] sinrom [0:@SEQ@*4-1];
  reg [8*@AB@-1:0] kc [0:@NL@*@SEQ@*@NKVH@-1];
  reg [8*@AB@-1:0] vc [0:@NL@*@SEQ@*@NKVH@-1];
  reg [31:0] scb [0:@SEQ@-1];
  initial begin
    $readmemh({MEMDIR, "wrom.hex"}, wrom);
    $readmemh({MEMDIR, "rq.hex"}, rqrom);
    $readmemh({MEMDIR, "silu.hex"}, silurom);
    $readmemh({MEMDIR, "cos.hex"}, cosrom);
    $readmemh({MEMDIR, "sin.hex"}, sinrom);
  end
  assign wrom_q = wrom[wrom_a];
  assign rq_q = rqrom[rq_a];
  assign silu_q = silurom[silu_a];
  assign cos_q = cosrom[rope_a];
  assign sin_q = sinrom[rope_a];
  assign k_q = kc[kv_a];
  assign v_q = vc[kv_a];
  assign sc_q = scb[sc_a];
  always @(posedge clk) begin
    if (kv_we) begin kc[kv_a] <= k_d; vc[kv_a] <= v_d; end
    if (sc_we) scb[sc_a] <= sc_d;
  end
endmodule

// ---------------------------------------------------------------------- chip = core + memories
module llm_chip #(parameter MEMDIR = "./")(
  input  wire clk, input wire rst_n, input wire start,
  input  wire [@TOKW@-1:0] tok_in, input wire [@POSW@-1:0] pos_in,
  output wire done, output wire [@TOKW@-1:0] tok_out, output wire signed [47:0] best_logit, output wire busy
);
  wire [@WAW@-1:0] wrom_a; wire [63:0] wrom_q; wire [@RQAW@-1:0] rq_a; wire [23:0] rq_q;
  wire [@KVAW@-1:0] kv_a; wire kv_we; wire [8*@AB@-1:0] k_d, v_d, k_q, v_q;
  wire [@POSW@-1:0] sc_a; wire sc_we; wire [31:0] sc_d, sc_q;
  wire [@SLAW@-1:0] silu_a; wire [15:0] silu_q; wire [@ROAW@-1:0] rope_a; wire [15:0] cos_q, sin_q;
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
    rep.update(WAW=bl(params["N_W"]), RQAW=bl(params["N_RQ"]), KVAW=bl(params["NL"] * params["SEQ"] * params["NKVH"]),
               SLAW=bl(params["N_SILU"]), ROAW=bl(params["SEQ"] * params["HS"] // 2))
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
