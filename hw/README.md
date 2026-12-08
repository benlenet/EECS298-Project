# KV260 integration (Step 7)

The presented design's block design and board software are in [kv260/hw/](../kv260/hw/) and [kv260/sw/board/](../kv260/sw/board/): SA-GRU, built and measured on the board. The plan below is for the earlier kernel in [hls/](../hls/) and was not carried out.

The plan:

1. Package the kernel as IP: set `package.output.syn=true` in [hls/hls_config.cfg](../hls/hls_config.cfg) and rerun `v++ -c --mode hls`.
2. Vivado 2026.2 project for the KV260 board files. Block design: Zynq UltraScale+ MPSoC → AXI DMA (MM2S → kernel `in`, kernel `out` → S2MM); kernel `s_axi_control` and the DMA's AXI-Lite on an HPM port; kernel `m_axi_gmem` on an HP port. Run connection automation, then validate.
3. Generate the bitstream and hardware handoff: `.bit` + `.hwh` for PYNQ (or `.xclbin` for XRT).
4. On the board, run [host/run_pynq.py](../host/run_pynq.py): it loads `weights_q.txt`, resets the states, replays `test_vectors.txt` frame by frame, times each frame with the Arm's monotonic clock and checks the rates against the C-sim's `hw_outputs.txt` bit for bit.

Hidden states never leave the kernel; per frame only N samples go in and N rates come out. Time the kernel alone as well (AXI timer or cycle counter) so the DMA overhead is visible.

Keep the Vivado project script (`create_bd.tcl` exported with `write_bd_tcl`) in this folder, not the generated project directory.
