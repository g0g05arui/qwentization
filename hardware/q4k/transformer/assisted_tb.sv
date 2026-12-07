`timescale 1ps/1ps
module assisted_tb;
    reg clk = 0, rst = 1;
    reg [148:0] packet = 0;
    wire decode_ready, decode_valid, out_valid;
    wire signed [31:0] result_a, result_b;
    q4k_assisted dut (
        .clk(clk), .rst(rst), .instruction(packet[46:0]), .operand(packet[48:47]),
        .decode_request(packet[49]), .subblock(packet[52:50]), .metadata(packet[148:53]),
        .decode_ready(decode_ready), .decode_valid(decode_valid), .out_valid(out_valid),
        .result_a(result_a), .result_b(result_b)
    );
    always #1000 clk = ~clk;
    string program_path, expected_path, vcd_path;
    integer program_file, expected_file, cycles = 0, checked = 0, requests = 0, words = 0;
    reg [31:0] a, b;
    initial begin
        if (!$value$plusargs("program=%s", program_path) ||
            !$value$plusargs("expected=%s", expected_path)) $fatal(1, "Missing paths");
        program_file = $fopen(program_path, "r");
        expected_file = $fopen(expected_path, "r");
        if (!program_file || !expected_file) $fatal(1, "Cannot open inputs");
        repeat (4) @(negedge clk);
        rst = 0;
        if ($value$plusargs("vcd=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(1, dut);
        end
        while (!$feof(program_file)) begin
            if ($fscanf(program_file, "%h\n", packet) != 1) $fatal(1, "Bad instruction");
            @(posedge clk);
            if (packet[49]) begin
                if (!decode_ready) $fatal(1, "Blocked transformer at cycle %0d", cycles);
                requests = requests + 1;
            end
            if (packet[48:47] != 0 && !decode_valid)
                $fatal(1, "Operand read before decode at cycle %0d", cycles);
            if (packet[48:47] == 3) words = words + 1;
            #10;
            if (out_valid !== packet[32]) $fatal(1, "Output-valid mismatch");
            if (out_valid) begin
                if ($fscanf(expected_file, "%h %h\n", a, b) != 2 ||
                    result_a !== a || result_b !== b)
                    $fatal(1, "Incorrect sub-block %0d: %h %h expected %h %h",
                           checked, result_a, result_b, a, b);
                checked = checked + 1;
            end
            cycles = cycles + 1;
            @(negedge clk);
        end
        if (!$feof(expected_file) || decode_valid || words != 8*checked || requests != words)
            $fatal(1, "Incomplete results/transformer transfers");
        $display("PASS outputs=%0d cycles=%0d begin_ps=8000 end_ps=%0t", checked, cycles, $time);
        $finish;
    end
endmodule
