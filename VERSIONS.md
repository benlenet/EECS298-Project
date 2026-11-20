# Tool versions

HLS results are not comparable across Vitis releases, so everyone uses the versions below. Change a version only with the whole team's agreement, and note the date here.

**November 2026:** the team agreed to move from 2025.1 to 2026.2.

| Tool | Version | Notes |
|---|---|---|
| AMD Vivado | 2026.2 | Block design and implementation ([hw/](hw/)) |
| AMD Vitis (HLS) | 2026.2 | Unified flow: `vitis-run` / `v++ --mode hls` with [hls/hls_config.cfg](hls/hls_config.cfg) |
| Target part | `xck26-sfvc784-2LV-c` | K26 SOM on the KR260 |
| Board image | TBD | Kria Ubuntu or PetaLinux; decide with the host path (PYNQ vs. XRT) |
| PYNQ | TBD | If the PYNQ host path is chosen |
| Python | ≥ 3.10 | Packages in [requirements.txt](requirements.txt) |

## Verified so far

### Vitis 2026.2 (Nov 18-19, 2026)

- `quant/export_hls.py --random-hidden H` for H = 16, 32, 64, then C simulation in the Vitis IDE / `vitis-run --csim`: 0 mismatches vs. the reference.
- C synthesis at a 4 ns clock: estimated Fmax 295 MHz (342 MHz on 2025.1), 59 cycles per neuron at H = 32 (57 on 2025.1). Full table in [paper/notes/resource_fit.md](paper/notes/resource_fit.md).
- Not yet re-checked on 2026.2: co-simulation.

### Vitis 2025.1 (Nov 2, 2026)

Base code checked on Windows 11 on Nov 2, 2026 with Vitis 2025.1, Python 3.14.7, PyTorch 2.15.0 (CPU), NumPy 2.5.4, SciPy 1.18.1, matplotlib 3.11.2, MinGW g++.

- `quant/export_hls.py --random-hidden 32`, then C simulation (g++ and `vitis-run --csim`) and C/RTL co-simulation (`vitis-run --cosim`): 0 mismatches vs. the reference.
- Data pipeline → training → sweep → export → g++ C-sim → CPU baseline, end to end on synthetic files in CASCADE's `.mat` format.
- `v++ -c --mode hls`: synthesizes at a 4 ns clock (estimated Fmax 342 MHz), ROW loop II = 1, 57 cycles per neuron-step at H = 32 (HLS estimate, not post-implementation).
