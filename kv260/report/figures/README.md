# Figures

Built by `build_figures.py` (`python report/figures/build_figures.py`). Each figure exists as `<name>.svg` and `<name>.png`; `visuals.html` shows all of them on one page. The numbers are copied from the design report and the result files named below.

| | File | What it shows | Evidence | Source |
|---|---|---|---|---|
| A1 | `algo_example_trace.svg` | The model turns a fluorescence trace into a spike rate, 267 ms behind real time | [fixed-sim] | report/figures/example_trace.json (from extract_example.py) |
| A2 | `algo_delay_zoom.svg` | Why the output is late: the model waits to see the fluorescence rise | [fixed-sim], [float-sim] | report/figures/example_trace.json; design report section 2 |
| A3 | `algo_gru_step.svg` | One step of the model: three gates decide what to keep of a 16-value memory | [analytic] | ref/fixed_gru.py; design report sections 2, 4 and 6 |
| A4 | `algo_accuracy_noise.svg` | Accuracy falls with noise, and the small causal model stays close to the large reference | [board], [float-sim] | results/board_test.json, results/final_test_rerun_cpu.json |
| A5 | `algo_bank_gain.svg` | A weight bank trained for an indicator or a cell type helps where the generalist is miscalibrated | [float-sim] | design report section 8 (results/n1_*.csv) |
| A6 | `algo_banks_ensemble.svg` | Two ways the same hardware changes behaviour without a new bitstream | [fixed-sim], [board] | design report sections 6, 8, 12.5 and 12.7 |
| B1 | `hw_system.svg` | The data path: two memory copies on the host around one kernel call | [board] | sw/board/sagru_host2.cpp; results/overnight/o1_host.csv, o2_board_c8.csv |
| B2 | `hw_kernel_datapath.svg` | Inside the kernel: one multiplier array, shared by 57,344 neurons | [board], [post-impl] | hls/src/sagru_kernel.h; results/overnight/o2_board_c8.csv |
| B3 | `hw_state_memory.svg` | Capacity is set by memory: 42 URAM blocks hold exactly 57,344 states | [post-impl], [analytic] | results/postimpl_v3a_c8_utilization.rpt; design report sections 5 and 13 |
| B4 | `hw_resources.svg` | Logic is cheap here; the state memory is the resource that runs out | [post-impl] | results/postimpl_v3a_c8_utilization.rpt |
| B5 | `hw_frame_time.svg` | Where a frame's time went: first the host copies were removed, then the kernel was halved | [board] | results/overnight/o0_profile.csv, o1_host.csv, o2_board_c8.csv |
| B6 | `hw_frame_clock.svg` | The fabric is idle 98% of the time, so the clock only needs to be fast around each frame | [board] | results/overnight/o2_power_c8.csv, o5_clkscale*.csv, o2_board_c8_soak.csv |
| B7 | `hw_power_latency.svg` | Clock scaling per frame breaks the trade between power and latency | [board] | results/overnight/o5_clock_*.csv, o5_clkscale.csv, o2_power_c8.csv |
| B8 | `hw_capacity.svg` | The FPGA runs four times more neurons than all four ARM cores, and stops at memory, not time | [board] | design report section 7 (results/board_bench_250mhz_burst.csv) |
| B9 | `hw_lanes_fabric.svg` | On the device: two lanes, each beside its half of the state memory | [post-impl] | report/figures/lanes_placement.json (extract_placement.tcl on the routed checkpoint); results/postimpl_v4_lanes_*.rpt |
| B10 | `hw_lanes_kernel.svg` | The two-lane kernel: two complete datapaths, joined only by FIFOs | [fixed-sim], [post-impl], [analytic] | hls/src/sagru_lanes.cpp; report/figures/lanes_placement.json |

For the presentation deck (dark style, not on the page): `hw_lanes_kernel_dark` and `hw_lanes_fabric_dark`. The kernel one leaves the top of the frame empty for the slide's own text. Their PNGs are rendered with `python report/figures/render_png.py hw_lanes_kernel_dark hw_lanes_fabric_dark --fonts <folder>`, where the folder holds the deck's typefaces (Space Grotesk, Space Mono) as .woff2 files; the fonts are not kept in the repository.
