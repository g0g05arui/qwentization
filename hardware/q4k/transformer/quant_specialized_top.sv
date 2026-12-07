`timescale 1ps/1ps
// Dedicated unpacking implementation of the same block interface.
module quant_specialized_top (
    input wire clk, rst, in_valid, cfg_lut,
    input wire [127:0] payload,
    output wire in_ready, out_valid,
    output wire [31:0] result
);
    quant_fp_top #(.SPECIALIZED(1)) core(
        .clk(clk), .rst(rst), .in_valid(in_valid), .cfg_lut(cfg_lut),
        .uop_valid(1'b0), .uop(52'b0), .uop_ready(),
        .payload(payload), .in_ready(in_ready), .out_valid(out_valid), .result(result)
    );
endmodule
