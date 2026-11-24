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

Nov 19, 2026: Vivado and Vitis moved from 2025.1 to 2026.2 (released Nov 16, 2026). From 2026.1 on, Vivado no longer has a license-free Standard Edition: install the Design Edition and generate the free Basic license (node-locked, renewed yearly) for each machine on the AMD licensing site. Kria SOMs are listed as supported in every tier.

## Verified so far

Everything below was run on Vitis 2025.1 and has not yet been rerun on 2026.2. Rerun C-sim, synthesis and co-sim on 2026.2 and update these results before using them in the paper.

Base code checked on Windows 11 on Nov 2, 2026 with Vitis 2025.1, Python 3.14.7, PyTorch 2.15.0 (CPU), NumPy 2.5.4, SciPy 1.18.1, matplotlib 3.11.2, MinGW g++.

- `quant/export_hls.py --random-hidden 32`, then C simulation (g++ and `vitis-run --csim`) and C/RTL co-simulation (`vitis-run --cosim`): 0 mismatches vs. the reference.
- Data pipeline → training → sweep → export → g++ C-sim → CPU baseline, end to end on synthetic files in CASCADE's `.mat` format.
- `v++ -c --mode hls`: synthesizes at a 4 ns clock (estimated Fmax 342 MHz), ROW loop II = 1, 57 cycles per neuron-step at H = 32 (HLS estimate, not post-implementation).
- Nov 24, 2026, deployed H = 16 model (`runs/H16_all_s1`), Vitis 2025.1: g++ C-sim at 1,000 neurons × 200 frames, 0 mismatches vs. the reference; synthesis 40 cycles per neuron-step, estimated Fmax 342 MHz. 2026.2 stopped at `part=xck26-sfvc784-2LV-c` with HLS 200-1023 ("not supported ... or does not have an appropriate license"): that machine had no Basic license file yet.
