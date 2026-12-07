`timescale 1ps/1ps
// Reuse the baseline ALU/register file. The sequencer selects the source for
// a MOV immediate and can send a packed word during a register-only operation.
module q4k_assisted (
    input  wire        clk, rst,
    input  wire [46:0] instruction,
    input  wire [95:0] metadata,
    input  wire [2:0]  subblock,
    input  wire        decode_request,
    input  wire [1:0]  operand,
    output wire        decode_ready, decode_valid, out_valid,
    output wire signed [31:0] result_a, result_b
);
    localparam RAW = 0, SCALE = 1, MINIMUM = 2, WEIGHTS = 3;
    wire [31:0] weights;
    wire [5:0] scale, minimum;
    q4k_transformer decoder (
        .clk(clk), .rst(rst), .in_valid(decode_request), .in_ready(decode_ready),
        .word(instruction[31:0]), .metadata(metadata), .subblock(subblock),
        .out_valid(decode_valid), .out_ready(operand == WEIGHTS),
        .weights(weights), .scale(scale), .minimum(minimum)
    );

    reg [31:0] data;
    always @* begin
        case (operand)
            SCALE:   data = {26'b0, scale};
            MINIMUM: data = {26'b0, minimum};
            WEIGHTS: data = weights;
            default: data = instruction[31:0];
        endcase
    end
    wire issue = operand == RAW || decode_valid;
    q4k_baseline core (
        .clk(clk), .rst(rst), .opcode(issue ? instruction[46:43] : 4'b0),
        .dst(instruction[42:40]), .src_a(instruction[39:37]), .src_b(instruction[36:34]),
        .use_data(instruction[33]), .data(data), .commit(issue && instruction[32]),
        .out_valid(out_valid), .result_a(result_a), .result_b(result_b)
    );
endmodule
