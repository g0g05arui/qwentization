`timescale 1ps/1ps
module quant_tb;
    parameter SPECIALIZED = 0;
    reg clk = 0, rst = 1, in_valid = 0;
    reg [128:0] packet = 0;
    reg [51:0] uop = 0;
    reg uop_valid = 0;
    wire in_ready, out_valid, uop_ready;
    wire [31:0] result;
    event start_dump;
    if (SPECIALIZED) begin : dedicated
        quant_specialized_top dut (
            .clk(clk), .rst(rst), .in_valid(in_valid), .cfg_lut(packet[128]),
            .payload(packet[127:0]), .in_ready(in_ready),
            .out_valid(out_valid), .result(result)
        );
        assign uop_ready = 0;
        always @(start_dump) $dumpvars(1, dut);
    end else begin : baseline
        quant_fp_top dut (
            .clk(clk), .rst(rst), .in_valid(in_valid), .cfg_lut(packet[128]),
            .uop(uop), .uop_valid(uop_valid), .uop_ready(uop_ready),
            .payload(packet[127:0]), .in_ready(in_ready),
            .out_valid(out_valid), .result(result)
        );
        always @(start_dump) $dumpvars(1, dut);
    end

    integer half_period;
    initial begin
        if (!$value$plusargs("half_period=%d", half_period)) half_period = 1000;
        forever #(half_period) clk = ~clk;
    end

    string program_path, expected_path, uop_path, vcd_path;
    integer program_file, expected_file, uop_file, blocks, checked = 0, cycles = 0;
    integer start_time, first_cycle = 0, last_cycle = 0;
    reg [31:0] expected;
    reg accepted, uop_accepted, bubbles;
    initial begin
        if (!$value$plusargs("program=%s", program_path) ||
            !$value$plusargs("expected=%s", expected_path) ||
            !$value$plusargs("blocks=%d", blocks)) $fatal(1, "Missing paths/blocks");
        program_file = $fopen(program_path, "r");
        expected_file = $fopen(expected_path, "r");
        if (!program_file || !expected_file) $fatal(1, "Cannot open inputs");
        if (!SPECIALIZED) begin
            if (!$value$plusargs("uops=%s", uop_path)) $fatal(1, "Missing instruction stream");
            uop_file = $fopen(uop_path, "r");
            if (!uop_file) $fatal(1, "Cannot open instruction stream");
        end
        bubbles = $test$plusargs("bubbles");
        repeat (4) @(negedge clk);
        rst = 0;
        start_time = $time;
        if ($value$plusargs("vcd=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            -> start_dump;
        end
        accepted = 1;
        uop_accepted = 1;
        while (checked < blocks || in_valid) begin
            if (accepted || !in_valid) begin
                in_valid = !$feof(program_file) && (!bubbles || cycles % 5 != 2);
                if (in_valid && $fscanf(program_file, "%h\n", packet) != 1)
                    $fatal(1, "Bad packet");
            end
            if (!SPECIALIZED && (uop_accepted || !uop_valid)) begin
                uop_valid = 0;
                if (!$feof(uop_file) && (!bubbles || cycles % 7 != 3)) begin
                    uop_valid = $fscanf(uop_file, "%h\n", uop) == 1;
                    if (!uop_valid && !$feof(uop_file)) $fatal(1, "Bad instruction");
                end
            end
            @(posedge clk);
            if (in_valid && in_ready === 1'bx)
                $fatal(1, "Unknown ready after %0d block outputs", checked);
            accepted = in_valid && in_ready;
            uop_accepted = uop_valid && uop_ready;
            #10;
            cycles = cycles + 1;
            if (out_valid === 1'b1) begin
                if ($fscanf(expected_file, "%h\n", expected) != 1 || result !== expected)
                    $fatal(1, "Block %0d: FP32 value %h expected %h", checked, result, expected);
                if (checked == 0) first_cycle = cycles;
                last_cycle = cycles;
                checked = checked + 1;
            end
            if (cycles - last_cycle > 1000) $fatal(1, "Timed out after %0d/%0d outputs", checked, blocks);
            @(negedge clk);
        end
        if (!$feof(expected_file) || checked != blocks) $fatal(1, "Incomplete results");
        if (!SPECIALIZED && (uop_valid || !$feof(uop_file))) $fatal(1, "Unused instructions");
        $display("PASS outputs=%0d cycles=%0d begin_ps=%0d end_ps=%0t first_cycle=%0d last_cycle=%0d",
                 checked, cycles, start_time, $time, first_cycle, last_cycle);
        $finish;
    end
endmodule
