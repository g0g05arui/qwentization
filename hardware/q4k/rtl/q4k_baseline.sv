`timescale 1ps/1ps
// Small programmable baseline, NOT an H100 execution-unit model.
// Instructions and operand words come from an external sequencer.
// A separate cycle-by-cycle program performs Q4_K decoding; there is no
// hardwired Q4_K decoder or constant microcode ROM for synthesis to fold.
module q4k_baseline (
    input wire clk,
    input wire rst,
    input wire [3:0] opcode,
    input wire [2:0] dst,
    input wire [2:0] src_a,
    input wire [2:0] src_b,
    input wire use_data,
    input wire [31:0] data,
    input wire commit,
    output reg out_valid,
    output wire signed [31:0] result_a,
    output wire signed [31:0] result_b
);
    localparam NOP = 0, MOV = 1, AND_OP = 2, OR_OP = 3,
               SRL = 4, SLL = 5, ADD = 6, MUL = 7, DP4A = 8;
    reg [31:0] registers [0:7];
    wire [31:0] a = registers[src_a];
    wire [31:0] b = use_data ? data : registers[src_b];
    // Do not charge bit-manipulation instructions for needless switching in
    // unused multipliers. This operand isolation is included in the cell area.
    wire [31:0] dot_a = opcode == DP4A ? a : 32'b0;
    wire [31:0] dot_b = opcode == DP4A ? b : 32'b0;
    wire [31:0] mul_a = opcode == MUL ? a : 32'b0;
    wire [31:0] mul_b = opcode == MUL ? b : 32'b0;
    reg [31:0] value;
    reg signed [31:0] dot;
    reg signed [8:0] qa;
    reg signed [7:0] xb;
    integer lane;
    always @* begin
        dot = 0;
        qa = 0;
        xb = 0;
        for (lane = 0; lane < 4; lane = lane + 1) begin
            qa = $signed({1'b0, dot_a[8*lane +: 8]});
            xb = $signed(dot_b[8*lane +: 8]);
            dot = dot + qa * xb;
        end
        case (opcode)
            MOV:    value = b;
            AND_OP: value = a & b;
            OR_OP:  value = a | b;
            SRL:    value = a >> b[4:0];
            SLL:    value = a << b[4:0];
            ADD:    value = a + b;
            MUL:    value = $signed(mul_a) * $signed(mul_b);
            DP4A:   value = dot;
            default: value = 0;
        endcase
    end
    integer r;
    always @(posedge clk) begin
        if (rst) begin
            for (r = 0; r < 8; r = r + 1)
                registers[r] <= 0;
            out_valid <= 0;
        end else begin
            if (opcode != NOP)
                registers[dst] <= value;
            out_valid <= commit;
        end
    end
    assign result_a = registers[6];
    assign result_b = registers[7];
endmodule
