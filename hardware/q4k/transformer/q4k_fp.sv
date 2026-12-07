`timescale 1ps/1ps

// HardFloat binary32 fused multiply-add, with registers between alignment,
// multiplication, addition, normalization and final rounding.
module q4k_fma (
    input wire clk, rst, start,
    input wire [32:0] a, b, c,
    output wire valid,
    output wire [32:0] result
);
    wire [23:0] ma, mb;
    wire [47:0] mc;
    wire [5:0] compact;
    wire [9:0] exponent;
    wire [4:0] alignment;
    wire [25:0] high_c;
    mulAddRecFNToRaw_preMul #(8, 24) align(
        1'b1, 2'b00, a, b, c, 3'b000, ma, mb, mc, compact, exponent, alignment, high_c
    );

    reg [3:0] active;
    reg [23:0] ma_r, mb_r;
    reg [47:0] c0, c1, product;
    reg [46:0] params0, params1, params2;
    reg [48:0] sum;
    wire invalid, nan, inf, zero, sign;
    wire signed [9:0] exp_out;
    wire [26:0] sig_out;
    reg [4:0] flags;
    wire [4:0] rounding_flags;
    reg signed [9:0] exp_r;
    reg [26:0] sig_r;

    always @(posedge clk) begin
        if (rst)
            active <= 0;
        else begin
            active <= {active[2:0], start};
            if (start) begin
                ma_r <= ma;
                mb_r <= mb;
                c0 <= mc;
                params0 <= {compact, exponent, alignment, high_c};
            end
            if (active[0]) begin
                product <= ma_r * mb_r;
                c1 <= c0;
                params1 <= params0;
            end
            if (active[1]) begin
                sum <= {1'b0, product} + {1'b0, c1};
                params2 <= params1;
            end
            if (active[2]) begin
                flags <= {invalid, nan, inf, zero, sign};
                exp_r <= exp_out;
                sig_r <= sig_out;
            end
        end
    end

    mulAddRecFNToRaw_postMul #(8, 24) normalize(
        params2[46:41], params2[40:31], params2[30:26], params2[25:0],
        sum, 3'b000, invalid, nan, inf, zero, sign, exp_out, sig_out
    );
    roundRawFNToRecFN #(8, 24, 0) rounding(
        1'b1, flags[4], 1'b0, flags[3], flags[2], flags[1], flags[0],
        exp_r, sig_r, 3'b000, result, rounding_flags
    );
    assign valid = active[3];
endmodule

// Eight ordered A/B pairs per block. The shared FMA updates both running
// sums and combines them with the global scales after the eighth pair.
module q4k_fp #(parameter INT_WIDTH = 23) (
    input wire clk, rst, in_valid,
    output wire in_ready,
    input wire signed [INT_WIDTH-1:0] a, b,
    input wire [47:0] scales, // {d, d_min, activation_scale}, all binary16
    output reg out_valid,
    output reg [31:0] result
);
    localparam [1:0] IDLE = 0, CONVERT = 1, ISSUE = 2, WAIT_FMA = 3;
    localparam [1:0] SUM_A = 0, SUM_B = 1, APPLY_D = 2, APPLY_MIN = 3;
    reg [1:0] state, operation;
    reg [2:0] group_index;
    reg [INT_WIDTH-1:0] held_a, held_b;
    reg [47:0] held_scales;
    reg [32:0] sum_a, sum_b, partial, factor, term;
    wire [32:0] fma_result, converted_int, wide_scale;
    wire [16:0] rec_scale;
    wire [31:0] ieee_result;
    wire complete;
    wire [15:0] scale = operation == APPLY_D ? held_scales[47:32] :
                        operation == APPLY_MIN ? held_scales[31:16] ^ 16'h8000 :
                        held_scales[15:0];
    wire [32:0] addend = operation == SUM_A ? sum_a :
                         operation == SUM_B ? sum_b :
                         operation == APPLY_MIN ? partial : 33'b0;
    wire [4:0] int_flags, scale_flags;
    fNToRecFN #(5, 11) recode_scale(scale, rec_scale);
    recFNToRecFN #(5, 11, 8, 24) widen_scale(1'b1, rec_scale, 3'b000, wide_scale, scale_flags);
    iNToRecFN #(INT_WIDTH, 8, 24) convert_int(
        1'b1, 1'b1, operation == SUM_A ? held_a : held_b, 3'b000, converted_int, int_flags
    );
    q4k_fma fma(clk, rst, state == ISSUE, factor, term, addend, complete, fma_result);
    recFNToFN #(8, 24) ieee(fma_result, ieee_result);

    assign in_ready = state == IDLE;
    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            operation <= SUM_A;
            group_index <= 0;
            sum_a <= 0;
            sum_b <= 0;
            out_valid <= 0;
        end else begin
            out_valid <= 0;
            case (state)
                IDLE: if (in_valid) begin
                    held_a <= a;
                    held_b <= b;
                    held_scales <= scales;
                    if (group_index == 0) begin
                        sum_a <= 0;
                        sum_b <= 0;
                    end
                    operation <= SUM_A;
                    state <= CONVERT;
                end
                CONVERT: begin
                    factor <= wide_scale;
                    term <= operation == APPLY_D ? sum_a :
                            operation == APPLY_MIN ? sum_b : converted_int;
                    state <= ISSUE;
                end
                ISSUE: state <= WAIT_FMA;
                WAIT_FMA: if (complete) begin
                    state <= CONVERT;
                    operation <= operation + 1'b1;
                    case (operation)
                        SUM_A: sum_a <= fma_result;
                        SUM_B: begin
                            sum_b <= fma_result;
                            if (group_index != 7) begin
                                group_index <= group_index + 1'b1;
                                state <= IDLE;
                            end
                        end
                        APPLY_D: partial <= fma_result;
                        APPLY_MIN: begin
                            result <= ieee_result;
                            out_valid <= 1;
                            group_index <= 0;
                            state <= IDLE;
                        end
                    endcase
                end
            endcase
        end
    end
endmodule
