# CNN-GRU H32 on Kria KV260

The fixed-point accelerator reads one fluorescence frame from PS DDR and writes the predicted spike rates back to DDR. Each frame supports up to 1,024 neurons. The kernel keeps the four most recent fluorescence samples and the 32-word GRU state for each neuron. Its weights come from the native-rate H32 holdout run `cnn-gru-native-h32-s0`. The build targets `xck26-sfvc784-2LV-c` with Vivado and Vitis HLS 2026.2.

## Artifacts

- [KV260 overlay ZIP](../../../results/cnn_gru_kv260/cnn_gru_kv260_overlay.zip) contains `cnn_gru_kv260.bit` and `cnn_gru_kv260.hwh` under matching names.
- [Vivado IP ZIP](../../../results/cnn_gru_kv260/xilinx_com_hls_cnn_gru_h32_1_0.zip) contains `xilinx.com:hls:cnn_gru_h32:1.0`.
- [HLS source, quantized weights, and replay vectors](../../../hls/cnn_gru) reproduce the software and RTL tests. The [fixture manifest](../../../results/cnn_gru_kv260/fixture_manifest.json) records the checkpoint, dataset hash, and selected CASCADE trials.
- [Verification summary](../../../results/cnn_gru_kv260/verification.json) records the measured simulation counts, synthesis estimates, routed timing, and archive checksums. [Quantization results](../../../results/cnn_gru_kv260/quantization.json) report agreement with the original floating-point checkpoint.

## Reproduce HLS

Run the following from the repository root with Python 3.11 or later. Use a short output path without spaces. The supplied weights and vectors are enough to run the Vitis flow.

```powershell
python hls/cnn_gru/configure.py E:/VitisWork/cnn_gru_hls_rebuild
```

In Vitis Unified IDE, create an HLS component from the generated `hls.cfg`. Run **C Simulation**, **C Synthesis**, **C/RTL Co-Simulation**, and **Package** in that order. C simulation uses `vectors.txt` by default. C/RTL co-simulation uses `cosim_vectors.txt` from the configuration file.

## Recreate the Vivado design

Extract the Vivado IP ZIP to an IP repository folder containing `component.xml`. With Vivado 2026.2 and the KV260 board files installed, run this from the repository root in a shell that has `vivado` on `PATH`.

```powershell
vivado -mode batch -source hw/scripts/kv260_cnn_gru/recreate_project.tcl -tclargs E:/VitisWork/cnn_gru_vivado_rebuild E:/VitisWork/cnn_gru_ip
```

The second argument is the directory containing the extracted `component.xml`. Open the generated `cnn_gru_kv260.xpr` and run **Generate Bitstream**. The Tcl recreates the block design, its AXI address assignments, and the top-level HDL wrapper. The PS controls the kernel over HPM1 at `0xB000_0000`, supplies input DDR access over HP0, and receives output DDR writes over HP1. The AXI interfaces and kernel use the same approximately 100 MHz PL clock.

## Verification status

| Check | Result |
|---|---|
| Vitis C simulation | 33,750 words and 375 reset replay words, zero mismatches |
| XSIM C/RTL co-simulation | 96 words and 15 reset replay words, zero mismatches |
| Vivado post-route timing | WNS +4.694 ns, TNS 0 ns, WHS +0.011 ns, THS 0 ns |
| KV260 hardware replay | Pending access to a physical board |

The HLS report estimates a maximum of 6,605,838 cycles for one frame. That is about 66 ms at the implemented clock, before host and DDR overhead. Use the current overlay for an initial functional replay.

On the board, allocate DDR buffers for the signed 16-bit inputs and outputs. Encode normalized fluorescence with 10 fractional bits and decode spike rates with 8 fractional bits. Preserve the order of neuron slots across frames. Assert the `reset` argument at the start of a new recording batch to clear both the convolution history and GRU state. Compare the output words against the supplied vectors before measuring throughput.
