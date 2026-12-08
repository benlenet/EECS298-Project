// Clock-enable generator for the kernel's hardware clock switch (GPU run, G3).
//
// The whole PL design (kernel, SmartConnect, the PS-side AXI port clocks) runs on one BUFGCE whose input is the PS
// clock pl_clk0 (250 MHz) and whose enable is `ce` from this module:
//   want_fast = 1   every cycle passes: the full 250 MHz.
//   want_fast = 0   one cycle in DIV passes (pulse skipping): on average 250 / DIV MHz, with the same 4 ns high and
//                   low times, so every path is timed exactly as at 250 MHz and there is only one clock domain.
// The clock never stops: the divider counter runs free on pl_clk0, has no reset and no enable, and `ce` is its
// output OR-ed with the request. Whatever want_fast does (stuck low, stuck high, glitching), the design keeps
// receiving clock pulses, so an AXI access from the host always completes.
// A BUFGCE gates glitch-free: it latches CE while its input is low.
//
// want_fast comes from the kernel (HLS output port, a register on the gated clock). It is synchronised with two
// flip-flops on the free clock; the kernel raises it in the first cycle of a call, so the clock is at full rate
// three free-running cycles later (12 ns), before the next slow pulse.
`timescale 1ns / 1ps
module sg_clkgate #(
    parameter integer DIV = 25              // slow mode: one pulse every DIV cycles (25: 10 MHz on average)
) (
    input  wire clk,                        // free-running pl_clk0
    input  wire want_fast,
    output wire ce
);
    (* ASYNC_REG = "TRUE" *) reg [1:0] wf = 2'b11;
    reg [7:0] cnt = 8'd0;
    reg       ce_r = 1'b1;
    always @(posedge clk) begin
        wf   <= {wf[0], want_fast};
        cnt  <= (cnt == DIV - 1) ? 8'd0 : cnt + 8'd1;
        ce_r <= wf[1] | (cnt == 8'd0);
    end
    assign ce = ce_r;
endmodule
