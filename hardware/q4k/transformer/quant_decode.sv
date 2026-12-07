`timescale 1ps/1ps
// Descriptor-driven unpacker. This stage accepts one four-weight word per cycle.
module quant_decode (
    input wire clk, rst, cfg_write, start, use_table,
    input wire [127:0] codebook,
    input wire [31:0] low_word, high_word, activations,
    input wire [2:0] low_pos, high_pos,
    input wire [7:0] low_mask, high_mask,
    input wire [3:0] low_width,
    output reg valid,
    output reg [31:0] decoded, decoded_x
);
    reg [127:0] table_entries;
    wire [31:0] weights;
    for (genvar lane = 0; lane < 4; lane = lane + 1) begin : lanes
        wire [7:0] lo = (low_word[8*lane +: 8] >> low_pos) & low_mask;
        wire [7:0] hi = (high_word[8*lane +: 8] >> high_pos) & high_mask;
        wire [7:0] code = lo | (hi << low_width);
        assign weights[8*lane +: 8] = use_table ? table_entries[8*code[3:0] +: 8] : code;
    end

    always @(posedge clk) begin
        if (cfg_write) table_entries <= codebook;
        if (rst)
            valid <= 0;
        else begin
            valid <= start;
            if (start) begin
                decoded <= weights;
                decoded_x <= activations;
            end
        end
    end
endmodule
