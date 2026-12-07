`timescale 1ps/1ps
// Runtime reduction recipe: reduce A, optionally reduce B, apply the block
// scale, then optionally apply either the minimum or the affine offset.
module quant_epilogue (
    input wire clk, rst, in_valid, first_group, last_group, use_min, use_offset,
    input wire signed [24:0] a, b,
    input wire [15:0] d, offset, dx, sx,
    output wire in_ready,
    output reg out_valid,
    output reg [31:0] result
);
    localparam [1:0] IDLE = 0, CONVERT = 1, ISSUE = 2, WAIT = 3;
    localparam [1:0] REDUCE_A = 0, REDUCE_B = 1, APPLY_D = 2, APPLY_OFFSET = 3;
    reg [1:0] state, operation;
    reg last, minimum, affine;
    reg [24:0] held_a, held_b;
    reg [15:0] held_d, held_offset, held_dx, held_sx;
    reg [32:0] sum_a, sum_b, partial, factor, term;
    wire [15:0] scale = operation == APPLY_D ? held_d :
                        operation == APPLY_OFFSET ? held_offset : held_dx;
    wire [32:0] addend = operation == REDUCE_A ? sum_a : operation == REDUCE_B ? sum_b :
                         operation == APPLY_OFFSET ? partial : 33'b0;
    wire [16:0] rec_scale, rec_sx;
    wire [32:0] wide_scale, wide_sx, int_fp, fma_result;
    wire [31:0] ieee;
    wire complete;
    fNToRecFN #(5, 11) recode_scale(scale, rec_scale);
    fNToRecFN #(5, 11) recode_sx(held_sx, rec_sx);
    recFNToRecFN #(5, 11, 8, 24) widen_scale(1'b1, rec_scale, 3'b000, wide_scale, );
    recFNToRecFN #(5, 11, 8, 24) widen_sx(1'b1, rec_sx, 3'b000, wide_sx, );
    iNToRecFN #(25, 8, 24) int_to_fp(1'b1, 1'b1,
        operation == REDUCE_B ? held_b : held_a, 3'b000, int_fp, );
    q4k_fma fma(clk, rst, state == ISSUE, factor, term, addend, complete, fma_result);
    recFNToFN #(8, 24) to_ieee(fma_result, ieee);
    assign in_ready = state == IDLE;

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            operation <= REDUCE_A;
            out_valid <= 0;
            sum_a <= 0;
            sum_b <= 0;
        end else begin
            out_valid <= 0;
            case (state)
                IDLE: if (in_valid) begin
                    if (first_group) begin
                        sum_a <= 0;
                        sum_b <= 0;
                    end
                    last <= last_group;
                    minimum <= use_min;
                    affine <= use_offset;
                    held_a <= a;
                    held_b <= b;
                    held_d <= d;
                    held_offset <= offset ^ {use_min, 15'b0};
                    held_dx <= dx;
                    held_sx <= sx;
                    operation <= REDUCE_A;
                    state <= CONVERT;
                end
                CONVERT: begin
                    factor <= wide_scale;
                    case (operation)
                        APPLY_D: term <= sum_a;
                        APPLY_OFFSET: term <= minimum ? sum_b : wide_sx;
                        default: term <= int_fp;
                    endcase
                    state <= ISSUE;
                end
                ISSUE: state <= WAIT;
                WAIT: if (complete) begin
                    state <= CONVERT;
                    case (operation)
                        REDUCE_A: begin
                            sum_a <= fma_result;
                            if (minimum) operation <= REDUCE_B;
                            else if (last) operation <= APPLY_D;
                            else state <= IDLE;
                        end
                        REDUCE_B: begin
                            sum_b <= fma_result;
                            if (last) operation <= APPLY_D;
                            else state <= IDLE;
                        end
                        APPLY_D: begin
                            partial <= fma_result;
                            if (minimum || affine) operation <= APPLY_OFFSET;
                            else begin
                                result <= ieee;
                                out_valid <= 1;
                                state <= IDLE;
                            end
                        end
                        APPLY_OFFSET: begin
                            result <= ieee;
                            out_valid <= 1;
                            state <= IDLE;
                        end
                    endcase
                end
            endcase
        end
    end
endmodule
