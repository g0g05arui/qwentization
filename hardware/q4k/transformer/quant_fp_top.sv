`timescale 1ps/1ps
// One runtime-configured block dot product. Input packets are consumed in
// order: a block descriptor, then one metadata packet and N raw words per
// group. The caller supplies addresses, never decoded weights or scales.
module quant_fp_top #(parameter SPECIALIZED = 0) (
    input wire clk, rst, in_valid, cfg_lut,
    input wire [127:0] payload,
    input wire uop_valid,
    input wire [51:0] uop,
    output wire in_ready, uop_ready,
    output wire out_valid,
    output wire [31:0] result
);
    localparam [2:0] BLOCK = 0, META = 1, WORD = 2, DRAIN = 3,
                     SCALE_A = 4, SCALE_B = 5, OFFER = 6;
    reg [2:0] state;
    reg [4:0] group_limit, group_index;
    reg [3:0] word_limit, word_index, low_width;
    reg [7:0] weight_bias, low_mask, high_mask;
    reg signed_code, nonlinear, use_min, use_offset;
    reg [15:0] d, offset, dx, sx;
    wire signed [8:0] local_scale, local_min;
    reg signed [20:0] dot;
    reg signed [12:0] activation_sum;
    reg signed [24:0] a, b;
    wire [31:0] codes, activations;
    wire decode_ready, decoded, decoded_last, fp_ready;
    wire accept = in_valid && in_ready;
    assign in_ready = state == BLOCK || state == META || (state == WORD && decode_ready);

    wire cfg_write = accept && state == BLOCK && cfg_lut;
    wire start = accept && state == WORD;
    wire meta_start = accept && state == META;
    wire last_word = word_index == word_limit;
    if (SPECIALIZED) begin : dedicated
        reg signed [8:0] scale_code, min_code;
        reg last_decoded_word;
        assign local_scale = scale_code;
        assign local_min = min_code;
        assign decoded_last = last_decoded_word;
        assign decode_ready = 1;
        assign uop_ready = 0;

        // Two raw fragments, still in their original byte or halfword.
        function automatic signed [8:0] unpack_scale(input [47:0] field);
            reg [7:0] lo;
            reg [15:0] hi;
            reg [7:0] code;
            begin
                lo = (field[7:0] >> field[26:24]) & field[38:31];
                hi = (field[23:8] >> field[30:27]) & {14'b0, field[40:39]};
                code = lo | {hi[3:0], 4'b0};
                unpack_scale = $signed({field[47] && code[7], code}) - $signed({3'b0, field[46:41]});
            end
        endfunction

        always @(posedge clk) begin
            if (start) last_decoded_word <= last_word;
            if (meta_start) begin
                scale_code <= unpack_scale(payload[47:0]);
                min_code <= unpack_scale(payload[95:48]);
            end
        end

        quant_decode decoder(
            .clk(clk), .rst(rst), .cfg_write(cfg_write), .start(start), .use_table(nonlinear),
            .codebook(payload), .low_word(payload[31:0]), .high_word(payload[63:32]),
            .activations(payload[95:64]), .low_pos(payload[98:96]), .high_pos(payload[101:99]),
            .low_mask(low_mask), .high_mask(high_mask), .low_width(low_width),
            .valid(decoded), .decoded(codes), .decoded_x(activations)
        );
    end else begin : programmable
        quant_issue issue(
            .clk(clk), .rst(rst), .cfg_write(cfg_write), .start(start), .meta_start(meta_start),
            .meta_program(payload[38:31] != 8'hff || use_min),
            .passthrough(low_mask == 8'hff && high_mask == 0 && !nonlinear),
            .reuse_weight(payload[102]), .last_word(last_word), .payload(payload),
            .uop_valid(uop_valid), .uop(uop), .uop_ready(uop_ready), .ready(decode_ready),
            .valid(decoded), .decoded_last(decoded_last), .decoded(codes), .decoded_x(activations),
            .local_scale(local_scale), .local_min(local_min)
        );
    end

    wire signed [16:0] product [0:3];
    wire signed [7:0] x [0:3];
    for (genvar lane = 0; lane < 4; lane = lane + 1) begin : lanes
        wire [7:0] q = decoded ? codes[lane*8 +: 8] : 8'b0;
        wire signed [8:0] w = $signed({signed_code && q[7], q}) - $signed({1'b0, weight_bias});
        assign x[lane] = decoded ? activations[lane*8 +: 8] : 8'b0;
        assign product[lane] = w * x[lane];
    end
    wire signed [20:0] subtotal = product[0] + product[1] + product[2] + product[3];
    wire signed [12:0] xs = x[0] + x[1] + x[2] + x[3];
    wire signed [20:0] scale_value = state == SCALE_A ? dot :
                                    state == SCALE_B ? {{8{activation_sum[12]}}, activation_sum} : 21'b0;
    wire signed [8:0] scale = state == SCALE_B ? local_min : local_scale;
    wire signed [24:0] scaled = scale_value * scale;
    quant_epilogue epilogue(
        .clk(clk), .rst(rst), .in_valid(state == OFFER), .in_ready(fp_ready),
        .first_group(group_index == 0), .last_group(group_index == group_limit),
        .use_min(use_min), .use_offset(use_offset), .a(a), .b(b),
        .d(d), .offset(offset), .dx(dx), .sx(sx), .out_valid(out_valid), .result(result)
    );

    always @(posedge clk) begin
        if (rst) begin
            state <= BLOCK;
            group_index <= 0;
            word_index <= 0;
            dot <= 0;
            activation_sum <= 0;
        end else begin
            case (state)
                BLOCK: if (accept && !cfg_lut) begin
                    {use_offset, use_min, nonlinear, signed_code, word_limit, group_limit,
                     low_width, high_mask, low_mask, weight_bias, offset, d} <= payload[72:0];
                    group_index <= 0;
                    state <= META;
                end
                META: if (accept) begin
                    {sx, dx} <= payload[127:96];
                    word_index <= 0;
                    dot <= 0;
                    activation_sum <= 0;
                    state <= WORD;
                end
                WORD, DRAIN: begin
                    if (decoded) begin
                        dot <= dot + subtotal;
                        activation_sum <= activation_sum + xs;
                        if (decoded_last) state <= SCALE_A;
                    end
                    if (accept) begin
                        word_index <= word_index + 1'b1;
                        if (last_word) state <= DRAIN;
                    end
                end
                SCALE_A: begin
                    a <= scaled;
                    state <= use_min ? SCALE_B : OFFER;
                end
                SCALE_B: begin
                    b <= scaled;
                    state <= OFFER;
                end
                OFFER: if (fp_ready) begin
                    group_index <= group_index + 1'b1;
                    state <= group_index == group_limit ? BLOCK : META;
                end
            endcase
        end
    end
endmodule
