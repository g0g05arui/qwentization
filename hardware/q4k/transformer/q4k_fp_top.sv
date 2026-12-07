`timescale 1ps/1ps
module q4k_fp_top #(parameter ASSISTED = 0) (
    input wire clk, rst,
    input wire [148:0] packet, // existing transformer packet; low 47 bits are the instruction
    input wire [47:0] scales,
    output wire out_valid,
    output wire [31:0] result,
    output wire overrun
);
    wire [46:0] instruction = packet[46:0];
    wire valid, fp_ready, blocked;
    wire signed [31:0] a, b;
    if (ASSISTED) begin : accelerated
        wire decode_ready, decode_valid;
        q4k_assisted core(
            .clk(clk), .rst(rst), .instruction(instruction),
            .metadata(packet[148:53]), .subblock(packet[52:50]),
            .decode_request(packet[49]), .operand(packet[48:47]),
            .decode_ready(decode_ready), .decode_valid(decode_valid),
            .out_valid(valid), .result_a(a), .result_b(b)
        );
        assign blocked = (packet[49] && !decode_ready) ||
                         (packet[48:47] != 0 && !decode_valid);
    end else begin : programmable
        q4k_baseline core(
            .clk(clk), .rst(rst), .opcode(instruction[46:43]), .dst(instruction[42:40]),
            .src_a(instruction[39:37]), .src_b(instruction[36:34]), .use_data(instruction[33]),
            .data(instruction[31:0]), .commit(instruction[32]),
            .out_valid(valid), .result_a(a), .result_b(b)
        );
        assign blocked = 0;
    end
    reg [47:0] committed_scales;
    always @(posedge clk)
        if (!rst && instruction[32]) committed_scales <= scales;

    // The largest valid |A| is 3,870,720; both A and B fit signed 23 bits.
    q4k_fp fp(clk, rst, valid, fp_ready, a[22:0], b[22:0],
              committed_scales, out_valid, result);
    assign overrun = blocked || (valid && !fp_ready);
endmodule
