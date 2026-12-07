`timescale 1ps/1ps
// Operand transformer only: no arithmetic, block storage, or floating point.
// metadata = the 12 scale/minimum bytes of a Q4_K block (byte 0 in bits 7:0).
// word = four consecutive bytes from qs[32*(subblock/2) + 4*word_index].
module q4k_transformer (
    input  wire        clk, rst,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [31:0] word,
    input  wire [95:0] metadata,
    input  wire [2:0]  subblock,
    output reg         out_valid,
    input  wire        out_ready,
    output reg  [31:0] weights,
    output reg  [5:0]  scale, minimum
);
    // Each group of three bytes contains fields for sub-block j and j+4.
    wire [1:0] j = subblock[1:0];
    wire [7:0] a = metadata[8*j       +: 8];
    wire [7:0] b = metadata[8*(j + 4) +: 8];
    wire [7:0] c = metadata[8*(j + 8) +: 8];
    assign in_ready = !out_valid || out_ready; // one-entry elastic pipeline

    integer lane;
    always @(posedge clk) begin
        if (rst)
            out_valid <= 0;
        else if (in_ready) begin
            out_valid <= in_valid;
            if (in_valid) begin
                // Low/high nibble becomes an unsigned byte for DP4A.
                for (lane = 0; lane < 4; lane = lane + 1)
                    weights[8*lane +: 8] <= {4'b0, word[8*lane + 4*subblock[0] +: 4]};
                scale   <= subblock[2] ? {a[7:6], c[3:0]} : a[5:0];
                minimum <= subblock[2] ? {b[7:6], c[7:4]} : b[5:0];
            end
        end
    end
endmodule
