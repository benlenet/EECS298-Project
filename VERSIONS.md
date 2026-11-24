# Tool versions

HLS results are not comparable across Vitis releases, so everyone uses the versions below. Change a version only with the whole team's agreement, and note the date here.

| Tool | Version | Notes |
|---|---|---|
| AMD Vivado | 2025.1 | Block design and implementation ([hw/](hw/)) |
| AMD Vitis (HLS) | 2025.1 | Unified flow: `vitis-run` / `v++ --mode hls` with [hls/hls_config.cfg](hls/hls_config.cfg) |
| Target part | `xck26-sfvc784-2LV-c` | K26 SOM on the KR260 |
| Board image | TBD | Kria Ubuntu or PetaLinux; decide with the host path (PYNQ vs. XRT) |
| PYNQ | TBD | If the PYNQ host path is chosen |
| Python | ≥ 3.10 | Packages in [requirements.txt](requirements.txt) |

## Verified so far

Base code checked on Windows 11 on Nov 2, 2026 with Vitis 2025.1, Python 3.14.7, PyTorch 2.15.0 (CPU), NumPy 2.5.4, SciPy 1.18.1, matplotlib 3.11.2, MinGW g++.

- `quant/export_hls.py --random-hidden 32`, then C simulation (g++ and `vitis-run --csim`) and C/RTL co-simulation (`vitis-run --cosim`): 0 mismatches vs. the reference.
- Data pipeline → training → sweep → export → g++ C-sim → CPU baseline, end to end on synthetic files in CASCADE's `.mat` format.
- `v++ -c --mode hls`: synthesizes at a 4 ns clock (estimated Fmax 342 MHz), ROW loop II = 1, 57 cycles per neuron-step at H = 32 (HLS estimate, not post-implementation).
