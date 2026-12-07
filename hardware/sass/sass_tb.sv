`timescale 1ps/1ps
module sass_tb;
    reg clk = 0, rst = 1;
    reg [69:0] i = 0;
    wire out_valid;
    wire [31:0] result;
    sass_baseline dut(.clk(clk), .rst(rst), .op(i[69:66]), .dst(i[65:60]), .ra(i[59:54]),
        .rb(i[53:48]), .rc(i[47:42]), .b_imm(i[41]), .pred(i[40]), .mod(i[39:32]),
        .data(i[31:0]), .out_valid(out_valid), .result(result));
    integer half_period = 1000, prog, exp, outputs = 0, cycles = 0;
    time begin_ps;
    reg [31:0] expected;
    string path;
    initial begin
        void'($value$plusargs("half_period=%d", half_period));
        fork forever #(half_period) clk = ~clk; join_none
        void'($value$plusargs("program=%s", path));
        prog = $fopen(path, "r");
        void'($value$plusargs("expected=%s", path));
        exp = $fopen(path, "r");
        if (!prog || !exp) $fatal(1, "need +program and +expected");
        repeat (4) @(negedge clk);
        rst = 0;
        begin_ps = $time;
        if ($value$plusargs("vcd=%s", path)) begin
            $dumpfile(path);
            $dumpvars(1, dut);
        end
        while ($fscanf(prog, "%h\n", i) == 1) begin
            @(posedge clk);
            #10;
            if (out_valid !== (i[69:66] == 15)) $fatal(1, "out_valid mismatch at cycle %0d", cycles);
            if (out_valid) begin
                if ($fscanf(exp, "%h\n", expected) != 1 || result !== expected)
                    $fatal(1, "output %0d: got %h expected %h", outputs, result, expected);
                outputs = outputs + 1;
            end
            cycles = cycles + 1;
            @(negedge clk);
        end
        if (!$feof(exp)) $fatal(1, "unconsumed expected outputs");
        $display("PASS outputs=%0d cycles=%0d begin_ps=%0t end_ps=%0t", outputs, cycles, begin_ps, $time);
        $finish;
    end
endmodule
