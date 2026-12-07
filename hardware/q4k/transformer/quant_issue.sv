`timescale 1ps/1ps
// Single-issue 32-bit integer datapath. Instructions use register operands
// or one inline constant. Loads and instruction delivery are outside the lane.
module quant_issue (
    input wire clk, rst, cfg_write, start, meta_start, meta_program, passthrough,
    input wire reuse_weight, last_word,
    input wire [127:0] payload,
    input wire uop_valid,
    input wire [51:0] uop,
    output wire uop_ready, ready,
    output reg valid, decoded_last,
    output reg [31:0] decoded, decoded_x,
    output reg signed [8:0] local_scale, local_min
);
    localparam [3:0] RAW_LO = 6, RAW_HI = 7, TABLE_0 = 8, IMM = 12;
    localparam [3:0] WEIGHTS = 6, REUSABLE = 7, METADATA = 8;
    localparam [2:0] SHR = 0, SHL = 1, AND = 2, OR = 3, AND_OR = 4, ADD = 5, PRMT = 6;

    reg [31:0] scratch [0:5];
    reg [31:0] table_words [0:3];
    reg [31:0] source_lo, source_hi, held_x, second_weights;
    reg pending, held_last;
    wire last = uop[51];
    wire [2:0] op = uop[50:48];
    wire [3:0] dest = uop[47:44];
    wire execute = uop_ready && uop_valid;
    assign uop_ready = pending;
    assign ready = !pending || (execute && last);

    wire [31:0] sources [0:15];
    for (genvar reg_id = 0; reg_id < 6; reg_id = reg_id + 1)
        assign sources[reg_id] = scratch[reg_id];
    for (genvar word_id = 0; word_id < 4; word_id = word_id + 1)
        assign sources[TABLE_0 + word_id] = table_words[word_id];
    assign sources[RAW_LO] = source_lo;
    assign sources[RAW_HI] = source_hi;
    assign sources[IMM] = uop[31:0];
    assign sources[13] = 0;
    assign sources[14] = 0;
    assign sources[15] = 0;
    wire [31:0] a = sources[uop[43:40]];
    wire [31:0] b = sources[uop[39:36]];
    wire [31:0] c = sources[uop[35:32]];
    wire [63:0] bytes = {b, a};
    wire [31:0] permuted;
    for (genvar lane = 0; lane < 4; lane = lane + 1) begin : permute
        wire [2:0] index = c[4*lane +: 3];
        // Byte selection (the __byte_perm subset used by llama.cpp).
        assign permuted[8*lane +: 8] = bytes[8*index +: 8];
    end
    reg [31:0] value;
    always @* begin
        case (op)
            SHR: value = a >> b[4:0];
            SHL: value = a << b[4:0];
            AND: value = a & b;
            OR: value = a | b;
            AND_OR: value = (a & b) | c;
            ADD: value = a + b;
            PRMT: value = permuted;
            default: value = 0;
        endcase
    end

    always @(posedge clk) begin
        if (cfg_write) begin
            {table_words[3], table_words[2], table_words[1], table_words[0]} <= payload;
        end
        if (rst) begin
            pending <= 0;
            valid <= 0;
        end else begin
            valid <= 0;
            if (execute) begin
                pending <= !last;
                case (dest)
                    WEIGHTS: begin
                        decoded <= value;
                        decoded_x <= held_x;
                        decoded_last <= held_last;
                        valid <= 1;
                    end
                    REUSABLE: second_weights <= value;
                    METADATA: begin
                        local_scale <= value[8:0];
                        local_min <= value[24:16];
                    end
                    default: scratch[dest[2:0]] <= value;
                endcase
            end
            if (meta_start) begin
                // Place the two raw fields in halfwords, like two narrow loads.
                source_lo <= {8'b0, payload[55:48], 8'b0, payload[7:0]};
                source_hi <= {payload[71:56], payload[23:8]};
                pending <= meta_program;
                if (!meta_program) begin
                    // Ordinary signed byte load or a literal unit scale.
                    local_scale <= $signed({payload[47] && payload[7], payload[7:0]});
                    local_min <= 0;
                end
            end
            if (start) begin
                pending <= !passthrough && !reuse_weight;
                if (passthrough || reuse_weight) begin
                    // The second nibble plane may be consumed as PRMT finishes.
                    decoded <= reuse_weight ? (pending ? value : second_weights) : payload[31:0];
                    decoded_x <= payload[95:64];
                    decoded_last <= last_word;
                    valid <= 1;
                end else begin
                    source_lo <= payload[31:0];
                    source_hi <= payload[63:32];
                    held_x <= payload[95:64];
                    held_last <= last_word;
                end
            end
        end
    end
endmodule
