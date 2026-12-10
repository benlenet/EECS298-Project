# The two measured bitstreams: identity, exact sources and build commands

Two bitstreams produced the headline board numbers. Each folder here holds the exact sources they were built from, taken from the commit that matches the copies the build itself staged (checked file by file), and the commands that built them.

| Folder | Bitstream md5 (7,797,692 bytes) | Headline numbers it produced [board] |
|---|---|---|
| `v3a_c8_250mhz/` | `40be675ede410625a7b61e96276f8d0e` | **57,344 neurons, 0.61 ms p99 end to end** at 30 Hz (`results/overnight/o2_board_c8.csv`, row `c8_single_paced_hybrid`: e2e_p99 614.1 us); host data path `results/overnight/o1_host.csv` |
| `k1_c4_burst_250mhz/` | `d789a46808f65a55b4d25c53ac575ebc` | 57,344 neurons, 2.32 ms p99 (`results/board_bench_250mhz_burst.csv`); **r = 0.827 on the test split streamed through the FPGA** (`results/board_test.json`, 22,384,652 outputs, 0 mismatches against the integer model; `results/final_test.json`) |

In the published snapshot each folder also contains the bitstream itself (`sagru.bit.bin`), the device-tree overlay compiled from the folder's `.dtso` (`sagru.dtbo`) and `shell.json`: together, the app folder `/lib/firmware/xilinx/sagru/` that `xmutil loadapp sagru` loads. In the local project the bitstreams live outside git (`<work>/bitstreams/`, `<work>/build/`).

## Tools

- Vitis HLS and Vivado 2026.2 (SW build 6713330, IP build 6713107), Windows 11, Vivado Basic licence; part `xck26-sfvc784-2LV-c`, board part `xilinx.com:kv260_som:part0:1.4` (`env/TOOLCHAIN_REPORT.md`).
- Device-tree compiler: `dtc` 1.7.0 from the Vitis install (`Vitis/bin/dtc.exe`). It reproduces the overlay installed on the board for the v3 build byte for byte (md5 below).
- A rebuild from these sources gives the same design. A byte-identical bitstream is not guaranteed (Vivado's results can depend on the machine and the tool version, and the published snapshot renames the project's identifiers); the committed bitstreams are the measured ones.

## `v3a_c8_250mhz/`: kernel v3 variant A, 8 recurrent columns per cycle (the 0.61 ms result)

Sources: local commit `1a4d467` ("Kernel v3 source behind compile-time flags", 2026-11-30 01:43) for the kernel, testbench, bank header and HLS scripts; `5ce9013` (01:59) for `hw/vivado/create_bd.tcl`; the overlay `hw/overlay/sagru_v3.dtso` is unchanged from `1a4d467` to the current version. Tag `overnight-known-good-3` marks the commit that recorded the board result.

```
# 1. HLS: C-sim against the golden vectors, C-synthesis for a 3.333 ns target, IP packaging (from this folder)
python hls/scripts/synth_kernel.py --name ip_v3a_c8_n57344_300 --tag h16d8relu_w12h12_v3 \
    --defines SG_C=8 SG_NMAX=57344 SG_V3_OFFSET SG_V3_WIDEMAP --clock-ns 3.333 \
    --steps csim synth package --extra package.output.format=ip_catalog
#    [HLS-est] II = 1, depth 43, 480 DSP; C-sim PASS

# 2. Vivado: block design, implementation at 250 MHz, bitstream (57 min)
vivado -mode batch -source hw/vivado/create_bd.tcl -tclargs <build>/ip_v3a_c8_n57344_300/comp/hls/impl/ip <out_dir> \
    250 xilinx.com:kv260_som:part0:1.4 6 Performance_ExplorePostRoutePhysOpt 1
#    arguments: ip_repo, out_dir, PL MHz, board part, jobs, implementation strategy, irq = 1 (completion interrupt to
#    pl_ps_irq0[0] for the UIO device of the v3 overlay)
#    [post-impl] WNS +0.028 ns, WHS +0.010 ns; 31,377 LUT, 480 DSP, 21 BRAM36, 42 URAM (results/postimpl_v3a_c8_*.rpt)
#    -> <out_dir>/sagru.bit.bin, md5 40be675ede410625a7b61e96276f8d0e

# 3. Overlay (deploy_v3.py does this on the board; same result with the dtc above)
sed 's/assigned-clock-rates = <[0-9]*>/assigned-clock-rates = <250000000>/' hw/overlay/sagru_v3.dtso > inst.dtso
dtc -@ -I dts -O dtb -o sagru.dtbo inst.dtso
```

| File | md5 |
|---|---|
| `sagru.bit.bin` | `40be675ede410625a7b61e96276f8d0e` (measured) |
| `sagru.dtbo`, as installed on the board for the v3 builds (source under the project's earlier internal name) | `fdb540145f12fd5f34b6abe7f637bd56`, recorded by `deploy_v3.py` when the first v3 build (variant A, C = 4) was installed at 250 MHz, and reproduced by `dtc` 1.7.0; the C = 8 install used the same overlay source and clock |
| `sagru.dtbo` in the published snapshot (renamed source; differs only in the firmware file name and the node and label names) | `6135ad0a70c448890b8967ca6631aba1` |
| `shell.json` | `acf58b619cb57bcfd0063880e7b6905d` (`{"shell_type": "XRT_FLAT", "num_slots": "1"}`, as on the board) |

Install and measure: `env/BOARD_SETUP.md`; `REPRODUCE.md`, step 4.

## `k1_c4_burst_250mhz/`: first board kernel with the burst memory interface, 4 columns per cycle (2.32 ms; r = 0.827 on the board)

Sources: local commit `9390396` ("Burst memory interface for the m_axi kernel", 2026-11-28 18:43) for every file; the overlay `hw/overlay/sagru.dtso` is unchanged from `2e2d2de` to the current version.

```
# 1. HLS (4.0 ns target, the script's default)
python hls/scripts/synth_kernel.py --name ip_k1_c4_n57344_wide --defines SG_C=4 SG_NMAX=57344 \
    --steps csim synth package --extra package.output.format=ip_catalog
#    [HLS-est] bursts inferred on gmem0 / gmem1 at 128 bits; II = 1, depth 34; C-sim PASS

# 2. Vivado (67 min)
vivado -mode batch -source hw/vivado/create_bd.tcl -tclargs <build>/ip_k1_c4_n57344_wide/comp/hls/impl/ip <out_dir> \
    250 xilinx.com:kv260_som:part0:1.4 8 Performance_ExplorePostRoutePhysOpt
#    [post-impl] WNS +0.054 ns; 26,329 LUT, 288 DSP, 27.5 BRAM36, 42 URAM (results/postimpl_k1_c4_n57344_burst_*.rpt)
#    -> sagru.bit.bin, md5 d789a46808f65a55b4d25c53ac575ebc

# 3. Overlay (250 MHz is written in the source)
dtc -@ -I dts -O dtb -o sagru.dtbo hw/overlay/sagru.dtso
```

| File | md5 |
|---|---|
| `sagru.bit.bin` | `d789a46808f65a55b4d25c53ac575ebc` (measured) |
| `sagru.dtbo` on the board | compiled on the board with Ubuntu's `dtc` at the first install (2026-11-28); its md5 was not recorded. `dtc` 1.7.0 gives `7aeda29336477dc6d4a0acfaaecba1be` for the same source under the earlier name |
| `sagru.dtbo` in the published snapshot (renamed source) | `c3b1e221a68a0fce4f8a72a20a56e731` |
| `shell.json` | `acf58b619cb57bcfd0063880e7b6905d` |
