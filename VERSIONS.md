# Tool versions

HLS results are not comparable across Vitis releases, so everyone uses the versions below. Change a version only with the whole team's agreement, and note the date here.

| Tool | Version | Notes |
|---|---|---|
| AMD Vivado | 2026.2 | Block design and implementation ([hw/](hw/)); free Basic license, see below |
| AMD Vitis (HLS) | 2026.2 | Unified flow: `vitis-run` / `v++ --mode hls` with [hls/hls_config.cfg](hls/hls_config.cfg) |
| Target part | `xck26-sfvc784-2LV-c` | K26 SOM on the KR260 |
| Board image | Kria Ubuntu | Chosen Nov 23; record the exact release when the board is flashed |
| PYNQ | TBD (Kria-PYNQ on Kria Ubuntu) | Host path chosen Nov 23 ([host/run_pynq.py](host/run_pynq.py)); record the release when installed |
| Python | ≥ 3.10 | Packages in [requirements.txt](requirements.txt) |

Nov 19, 2026: the team agreed to move Vivado and Vitis from 2025.1 to 2026.2 (released Nov 16, 2026). From 2026.1 on, Vivado no longer has a license-free Standard Edition: install the Design Edition and generate the free Basic license (node-locked, renewed yearly) for each machine on the AMD licensing site. Kria SOMs are listed as supported in every tier. The Basic license covers HLS, Vivado synthesis and implementation, but on Nov 24 xsim refused to start under it ("Could not obtain the necessary license for Simulator"), which blocks C/RTL co-simulation.

## Verified so far

### Vitis 2026.2

Nov 18–19, 2026 (`aidan/resource-fit`; **sequential kernel**, random weights; see the note on kernel versions in [paper/notes/resource_fit.md](paper/notes/resource_fit.md)):

- `quant/export_hls.py --random-hidden H` for H = 8, 16, 32, 64, then C simulation in the Vitis IDE / `vitis-run --csim`: 0 mismatches vs. the reference.
- C synthesis at a 4 ns clock: estimated Fmax 295 MHz (342 MHz on 2025.1), 59 cycles per neuron at H = 32 (57 on 2025.1). Full table in [paper/notes/resource_fit.md](paper/notes/resource_fit.md).
- `BIND_STORAGE ... impl=lutram` on `w_hh` cuts BRAM at H = 64 from 269 to 77 blocks.

Nov 24, 2026 (`ben/training`; deployed model `runs/H16_all_s1`):

- Sequential kernel: 42 cycles per neuron, DSP 71 / BRAM 20 / LUT 9,317 / FF 8,530, identical to the H = 16 row of the Nov 19 table.
- Interleaved kernel (current): 16 cycles per neuron, STEP loop II = 1; both kernels at 3.39 ns estimated, flagged 0.47 ns over the 4 ns target after HLS's 1.08 ns uncertainty. g++ C-sim at 1,000 neurons × 200 frames (synthetic traces): 0 mismatches. `tests/test_kernel_csim.py` repeats a small C-sim in the test suite.
- Interleaved kernel, out-of-context place and route (`vitis-run --mode hls --impl`): meets the 4 ns clock, WNS +0.147 ns; LUT 3,601 / FF 4,051 / DSP 55 / BRAM 19.
- C/RTL co-simulation (`vitis-run --cosim`, 1,000 neurons × 20 frames): not run. Its C testbench passed (0 mismatches), then xsim stopped for lack of a simulator license (see above).

### Vitis 2025.1 (Nov 2–24, 2026)

Base code checked on Windows 11 on Nov 2, 2026 with Vitis 2025.1, Python 3.14.7, PyTorch 2.15.0 (CPU), NumPy 2.5.4, SciPy 1.18.1, matplotlib 3.11.2, MinGW g++.

- `quant/export_hls.py --random-hidden 32`, then C simulation (g++ and `vitis-run --csim`) and C/RTL co-simulation (`vitis-run --cosim`): 0 mismatches vs. the reference.
- Data pipeline → training → sweep → export → g++ C-sim → CPU baseline, end to end on synthetic files in CASCADE's `.mat` format.
- `v++ -c --mode hls`: synthesizes at a 4 ns clock (estimated Fmax 342 MHz), ROW loop II = 1, 57 cycles per neuron-step at H = 32 (HLS estimate, not post-implementation).
- Nov 24, 2026, deployed H = 16 model (`runs/H16_all_s1`), sequential kernel: g++ C-sim at 1,000 neurons × 200 frames, 0 mismatches vs. the reference; synthesis 40 cycles per neuron-step, estimated Fmax 342 MHz. (A first 2026.2 attempt that day stopped at `part=xck26-sfvc784-2LV-c` with HLS 200-1023, "not supported ... or does not have an appropriate license", before the machine's license was set up.)
