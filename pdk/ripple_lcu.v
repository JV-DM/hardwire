// Ripple-carry implementation of Yosys' $lcu (carry chain) cell: minimum-area adders.
(* techmap_celltype = "$lcu" *)
module _80_lcu_ripple (P, G, CI, CO);
  parameter WIDTH = 2;
  (* force_downto *) input [WIDTH-1:0] P, G;
  input CI;
  (* force_downto *) output [WIDTH-1:0] CO;
  genvar i;
  generate for (i = 0; i < WIDTH; i = i + 1) begin : r
    if (i == 0) begin : f
      assign CO[i] = G[i] | (P[i] & CI);
    end else begin : n
      assign CO[i] = G[i] | (P[i] & CO[i-1]);
    end
  end endgenerate
endmodule
