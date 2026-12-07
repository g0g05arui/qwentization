`timescale 1ps/1ps
module fp_tb;
    parameter ASSISTED = 0;
    reg clk = 0, rst = 1;
    reg [196:0] input_word = 0;
    wire valid, overrun;
    wire [31:0] result;
`ifdef MAPPED
    q4k_fp_top dut (
`else
    q4k_fp_top #(.ASSISTED(ASSISTED)) dut (
`endif
        .clk(clk), .rst(rst), .packet(input_word[148:0]), .scales(input_word[196:149]),
        .out_valid(valid), .result(result), .overrun(overrun)
    );
    integer half_period;
    initial begin
        if (!$value$plusargs("half_period=%d", half_period)) half_period = 1000;
        forever #(half_period) clk = ~clk;
    end
    string program_path, expected_path, vcd_path;
    integer program_file, expected_file, blocks, checked = 0, cycles = 0;
    integer start_time, first_cycle = 0, last_cycle = 0;
    reg [31:0] expected;
    initial begin
        if (!$value$plusargs("program=%s", program_path) ||
            !$value$plusargs("expected=%s", expected_path) ||
            !$value$plusargs("blocks=%d", blocks)) $fatal(1, "Missing paths/blocks");
        program_file = $fopen(program_path, "r");
        expected_file = $fopen(expected_path, "r");
        if (!program_file || !expected_file) $fatal(1, "Cannot open inputs");
        repeat (4) @(negedge clk);
        rst = 0;
        start_time = $time;
        if ($value$plusargs("vcd=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(1, dut);
        end
        while (!$feof(program_file) || checked < blocks) begin
            if (!$feof(program_file)) begin
                if ($fscanf(program_file, "%h\n", input_word) != 1)
                    $fatal(1, "Bad instruction");
            end else begin
                input_word[148:0] = 0; // drain the FP stage after the last integer result
            end
            @(posedge clk);
            if (overrun !== 1'b0) $fatal(1, "Lost operand or busy FP stage at cycle %0d", cycles);
            #10;
            cycles = cycles + 1;
            if (valid === 1'b1) begin
                if ($fscanf(expected_file, "%h\n", expected) != 1 || result !== expected)
                    $fatal(1, "Block %0d: FP32 value %h expected %h", checked, result, expected);
                if (checked == 0) first_cycle = cycles;
                last_cycle = cycles;
                checked = checked + 1;
            end
            if (cycles > 1000*blocks + 64) $fatal(1, "Missing outputs");
            @(negedge clk);
        end
        if (!$feof(expected_file) || checked != blocks) $fatal(1, "Incomplete results");
        $display("PASS outputs=%0d cycles=%0d begin_ps=%0d end_ps=%0t first_cycle=%0d last_cycle=%0d",
                 checked, cycles, start_time, $time, first_cycle, last_cycle);
        $finish;
    end
endmodule
