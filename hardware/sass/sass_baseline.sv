`timescale 1ps/1ps
// Single-issue, single-cycle core for the SASS subset of llama.cpp's Q4_0/Q4_K
// matvec loops (semantics: execute() in sass.py). One thread, 56 registers,
// R63 = RZ, one predicate. Instructions and load data come from an external
// sequencer. Unused arithmetic units see zero operands (operand isolation).
module sass_baseline #(parameter NREGS = 56) (
    input wire clk, rst,
    input wire [3:0] op,
    input wire [5:0] dst, ra, rb, rc,
    input wire b_imm, pred,
    input wire [7:0] mod,
    input wire [31:0] data,
    output reg out_valid,
    output reg [31:0] result
);
    localparam NOP = 0, MOV = 1, LD = 2, LOP3 = 3, SHF = 4, PRMT = 5, IMAD = 6, IMADHI = 7,
               IDP4A = 8, ISETP = 9, I2FP = 10, H2F = 11, FFMA = 12, FMUL = 13, FADD = 14, ST = 15;
    reg [31:0] r [0:NREGS-1];
    reg p0;
    wire [31:0] a = ra < NREGS ? r[ra] : 0, c = rc < NREGS ? r[rc] : 0;
    wire [31:0] b = b_imm ? data : rb < NREGS ? r[rb] : 0;
    function [31:0] ftz(input [31:0] x);
        ftz = x[30:23] == 0 ? {x[31], 31'b0} : x;
    endfunction

    // Integer multiply-add (IMAD, IMAD.HI) and four-lane signed dot product.
    wire mul = op == IMAD || op == IMADHI, dp = op == IDP4A;
    wire [63:0] product = (mul ? a : 32'b0) * (mul ? b : 32'b0);
    wire [31:0] da = dp ? a : 0, db = dp ? b : 0;
    wire signed [31:0] dot = $signed(da[7:0]) * $signed(db[7:0]) + $signed(da[15:8]) * $signed(db[15:8])
                           + $signed(da[23:16]) * $signed(db[23:16]) + $signed(da[31:24]) * $signed(db[31:24]);
    // LOP3 truth table and PRMT byte select.
    wire [63:0] bytes = {c, a};
    reg [31:0] logic3, permute;
    integer i;
    always @* begin
        for (i = 0; i < 32; i = i + 1) logic3[i] = mod[{a[i], b[i], c[i]}];
        for (i = 0; i < 4; i = i + 1) permute[8*i +: 8] = bytes[8*b[4*i +: 3] +: 8];
    end

    // binary32 FMA (also FMUL, FADD), int->fp32 and fp16->fp32, all with FTZ.
    wire fp = op == FFMA || op == FMUL || op == FADD;
    wire [31:0] x = fp ? ftz(a) : 0, y = op == FADD ? 32'h3f800000 : fp ? ftz(b) : 0;
    wire [31:0] z = op == FMUL ? 32'h80000000 : op == FADD ? ftz(b) : op == FFMA ? ftz(c) ^ {mod[0], 31'b0} : 0;
    wire [15:0] h = op != H2F ? 16'b0 : mod[0] ? a[31:16] : a[15:0];
    wire [32:0] rx, ry, rz, fma_rec, int_rec, half_wide;
    wire [16:0] half_rec;
    wire [31:0] fp_out;
    fNToRecFN #(8, 24) recode_x(x, rx);
    fNToRecFN #(8, 24) recode_y(y, ry);
    fNToRecFN #(8, 24) recode_z(z, rz);
    mulAddRecFN #(8, 24) fma(1'b1, 2'b00, rx, ry, rz, 3'b000, fma_rec, );
    iNToRecFN #(32, 8, 24) convert_int(1'b1, 1'b1, op == I2FP ? a : 32'b0, 3'b000, int_rec, );
    fNToRecFN #(5, 11) recode_half(h, half_rec);
    recFNToRecFN #(5, 11, 8, 24) widen_half(1'b1, half_rec, 3'b000, half_wide, );
    recFNToFN #(8, 24) to_ieee(op == I2FP ? int_rec : op == H2F ? half_wide : fma_rec, fp_out);

    reg [31:0] value;
    always @* case (op)
        MOV: value = b;
        LD: value = data;
        LOP3: value = logic3;
        SHF: value = mod[1] ? a << b[4:0] : mod[0] ? $signed(c) >>> b[4:0] : c >> b[4:0];
        PRMT: value = permute;
        IMAD: value = product[31:0] + c;
        IMADHI: value = product[63:32] + c;
        IDP4A: value = dot + c;
        I2FP, H2F, FFMA, FMUL, FADD: value = ftz(fp_out);
        default: value = 0;
    endcase
    wire write = op != NOP && op != ISETP && op != ST && (!pred || p0) && dst < NREGS;

    integer n;
    always @(posedge clk) begin
        if (rst) begin
            for (n = 0; n < NREGS; n = n + 1) r[n] <= 0;
            p0 <= 0;
            out_valid <= 0;
        end else begin
            if (write) r[dst] <= value;
            if (op == ISETP) p0 <= $signed(a) > $signed(b);
            if (op == ST) result <= a;
            out_valid <= op == ST;
        end
    end
endmodule
