`timescale 1ps/1ps
module baseline_tb;
    reg clk = 0;
    reg rst = 1;
    reg [46:0] instruction = 0;
    wire out_valid;
    wire signed [31:0] result_a, result_b;
    q4k_baseline dut (
        .clk(clk), .rst(rst),
        .opcode(instruction[46:43]), .dst(instruction[42:40]),
        .src_a(instruction[39:37]), .src_b(instruction[36:34]),
        .use_data(instruction[33]), .commit(instruction[32]),
        .data(instruction[31:0]),
        .out_valid(out_valid), .result_a(result_a), .result_b(result_b)
    );
    always #1000 clk = ~clk; // 2 ns period (500 MHz)
    string program_path, expected_path, vcd_path;
    integer program_file, expected_file, status, checked = 0, cycles = 0;
    reg [31:0] expected_a, expected_b;
    initial begin
        if (!$value$plusargs("program=%s", program_path) ||
            !$value$plusargs("expected=%s", expected_path))
            $fatal(1, "program and expected files are required");
        program_file = $fopen(program_path, "r");
        expected_file = $fopen(expected_path, "r");
        if (!program_file || !expected_file)
            $fatal(1, "Cannot open input files");
        repeat (4) @(negedge clk);
        rst = 0;
        if ($value$plusargs("vcd=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            // The netlist is flat: depth 1 includes every physical cell net
            // without recording non-physical internals of functional models.
            $dumpvars(1, dut);
        end
        while (!$feof(program_file)) begin
            status = $fscanf(program_file, "%h\n", instruction);
            if (status != 1) $fatal(1, "Malformed instruction");
            @(posedge clk);
            #10; // allow both RTL nonblocking assignments and gate evaluation
            if (out_valid !== instruction[32])
                $fatal(1, "Output-valid mismatch at cycle %0d", cycles);
            if (instruction[32]) begin
                status = $fscanf(expected_file, "%h %h\n", expected_a, expected_b);
                if (status != 2) $fatal(1, "Missing expected result");
                if (result_a !== expected_a || result_b !== expected_b)
                    $fatal(1, "Result %0d: got %0d,%0d expected %0d,%0d",
                        checked, result_a, result_b, $signed(expected_a), $signed(expected_b));
                checked = checked + 1;
            end
            cycles = cycles + 1;
            @(negedge clk);
        end
        if (!$feof(expected_file)) $fatal(1, "Unconsumed expected outputs");
        $display("PASS outputs=%0d cycles=%0d begin_ps=8000 end_ps=%0t", checked, cycles, $time);
        $fclose(program_file);
        $fclose(expected_file);
        $finish;
    end
endmodule
