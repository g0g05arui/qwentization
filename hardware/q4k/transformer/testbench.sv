`timescale 1ps/1ps
module testbench;
    reg clk = 0, rst = 1, in_valid = 0, out_ready = 0;
    wire in_ready, out_valid;
    reg [174:0] vectors [0:16383];
    reg [174:0] packet = 0;
    wire [31:0] weights;
    wire [5:0] scale, minimum;
    q4k_transformer dut (
        .clk(clk), .rst(rst), .in_valid(in_valid), .in_ready(in_ready),
        .word(packet[75:44]), .metadata(packet[171:76]), .subblock(packet[174:172]),
        .out_valid(out_valid), .out_ready(out_ready),
        .weights(weights), .scale(scale), .minimum(minimum)
    );
    always #1000 clk = ~clk;
    string path;
    integer count, sent = 0, received = 0, cycles = 0, stalls = 0;
    reg [31:0] random_bits = 32'h1ace471;
    reg blocked = 0, held = 0;
    reg [44:0] saved;
    initial begin
        if (!$value$plusargs("vectors=%s", path) || !$value$plusargs("count=%d", count))
            $fatal(1, "Missing vectors/count");
        $readmemh(path, vectors, 0, count-1);
        repeat (2) @(negedge clk);
        rst = 0;
        packet = vectors[0]; in_valid = 1;
        @(negedge clk);
        if (!out_valid) $fatal(1, "Expected one-cycle output latency");
        rst = 1; // reset must discard even a stalled pending packet
        @(negedge clk);
        if (out_valid) $fatal(1, "Reset did not flush the pipeline");
        rst = 0; in_valid = 0;
        while (received < count) begin
            // First 128 packets run without bubbles; then exercise stalls.
            random_bits = {random_bits[30:0],
                random_bits[31]^random_bits[21]^random_bits[1]^random_bits[0]};
            out_ready = sent < 128 || sent == count ||
                        (random_bits[0] && cycles % 37 >= 7);
            in_valid = sent < count && (blocked || sent < 128 || random_bits[1]);
            if (sent < count) packet = vectors[sent];
            @(posedge clk);
            if (held && {out_valid, weights, scale, minimum} !== saved)
                $fatal(1, "Output changed while stalled");
            held = out_valid && !out_ready;
            saved = {out_valid, weights, scale, minimum};
            if (held) stalls = stalls + 1;
            if (out_valid && out_ready) begin
                if ({weights, scale, minimum} !== vectors[received][43:0])
                    $fatal(1, "Incorrect packet %0d", received);
                received = received + 1;
            end
            blocked = in_valid && !in_ready;
            if (in_valid && in_ready) sent = sent + 1;
            if (cycles < 128 && cycles > 0 && received != cycles)
                $fatal(1, "Did not sustain one packet per cycle");
            cycles = cycles + 1;
            if (cycles > 10*count) $fatal(1, "Timed out");
            @(negedge clk);
        end
        if (sent != count || !stalls) $fatal(1, "Incomplete handshake coverage");
        $display("PASS: %0d packets; one-cycle latency; full-rate, bubbles, stalls, reset", count);
        $finish;
    end
endmodule
