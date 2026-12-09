# Toolchain and capability report (Phase 0, M0)

Date: 2026-11-24. Machine: Windows 11 Home (10.0.26300) laptop.

## Capability tier

**Tier: T3 (2026-11-28).** The user turned Smart App Control off; with the Vivado Basic license the AMD tools now run: HLS C-sim, C-synthesis and out-of-context implementation, Vivado block design, implementation and bitstreams for the KV260. A full system was built and runs bit-exact on the board (`EXPERIMENTS.md`, 2026-11-28).

| Tier | Available? | Notes |
|---|---|---|
| T1 HLS C-sim + C-synthesis | **Yes** | C/RTL co-sim works for the smoke kernel; for the SA-GRU kernel the RTL-testbench generation step fails without a diagnostic (see `EXPERIMENTS.md`), so RTL correctness is checked on the board |
| T2 OOC implementation | **Yes** | `vitis-run --impl` (smoke kernel) |
| T3 Full KV260 design | **Yes** | `hw/vivado/create_bd.tcl`, timing closed at 250 MHz with `hw/vivado/reimpl.tcl` |
| T4 DFX | Not tried | Basic tier: UG973 says no DFX; the license file lists PartialReconfiguration. AMD's prebuilt K26 DFX example can be measured on the board without our own partial bitstreams |
| C-sim outside the AMD tools | Yes | laptop (MinGW g++ from the AMD install) and the KV260 (g++ 11.4) |
| Board access | Yes | SSH key, Ubuntu 22.04.5, no PYNQ; `u-dma-buf` v5.6.2 built on the board |

Earlier state (kept for the record): T0 from 2026-11-24 to 2026-11-28, first without a license, then with Smart App Control refusing AMD's own DLLs.

## Inventory

| Item | Finding |
|---|---|
| AMD install | `C:\AMDDesignTools\2026.2` (Vitis Unified 2026.2, Vivado, Model Composer), `C:\AMDDesignTools\2026.2\Vitis\bin\{v++,vitis-run}.bat`, `C:\AMDDesignTools\2026.2\Vivado\bin\vivado.bat`, settings in `Vitis\settings64.bat` and `Vivado\settings64.bat` |
| Vitis/Vivado version | 2026.2 (SW build 6713330; vivado IP build 6713107). Install finished 2026-11-24 00:27 |
| Legacy `vitis_hls` | Not present: only `v++ --mode hls` / `vitis-run --mode hls` |
| CPU | AMD Ryzen AI 9 HX 370, 12 cores / 24 threads |
| RAM | 31.1 GB total, ~7 GB free while Vitis IDE, browsers etc. are open |
| Disk | C: 1.2 TB free |
| GPU | NVIDIA RTX 5080 Laptop, 16 GB, driver 591.84; PyTorch 2.11.0+cu128 sees it |
| Python | 3.15 and 3.12 installed; project venv uses 3.12 at `C:\Users\areeb\sagru-work\venv` (pinned in `env/requirements.txt`) |
| Compiler | g++ 9.5.0 (MinGW, shipped with the AMD tools), used for the open C-sim path |
| WSL / Docker / make / gh | not installed |
| Windows environment variables | none set for `XILINX_*` or licenses |

## HLS smoke test

Command wrapper: `hls/scripts/hlsrun.py` (new-style CLI, `vitis-run`/`v++`; falls back to legacy Tcl).
Smoke kernel: `hls/smoke/` (64-tap dot product, `ap_fixed<16,6>`).

| Step | Result |
|---|---|
| C-sim via `vitis-run --mode hls --csim` | **Fails**: `ERROR: [HLS 200-1023] Part 'xck26-sfvc784-2LV-c' is not supported. It is either unknown, not installed or does not have an appropriate license.` |
| Any other part (xczu5ev, xczu3eg, xc7z020, xc7a35t, xcku5p) | Same error; `list_part` returns 0 parts |
| C-synthesis, co-sim, implementation, export | Not reachable, same cause |
| Vivado batch launch | **Fails**: `ERROR: [Common 17-3969] Vivado Design Suite cannot be launched because a valid license was not found.` |
| Device files | Present on disk: `2026.2/data/parts/xilinx/zynquplus/.../xck26` (so the install is fine; the part list is empty for licensing reasons) |
| C-sim of the same C++ with g++ and open-source `Xilinx/HLS_arbitrary_Precision_Types` | **Works** (`out=5.812500 ref=5.812500`) |
| Running locally built programs | Smoke kernel and two or more fixed-point test builds ran on 2026-11-24. A later build of the same harness was refused: `WinError 4551: An Application Control policy has blocked this file`. |

Vivado board files for the KV260 were not probed because Vivado cannot start. To check once licensed: `get_board_parts *kv260*`.

## License finding (2026.2)

From the project brief (section 4 table): from 2026.1 on, even the free tier needs a license file. UG973 (online, 2026.1 pages, read 2026-11-24) agrees: "From 2026.1, a valid license file must be installed and accessible to AMD Vivado before the tool can be launched." The observed launch error is consistent with that. No license file, server or environment variable is configured on this machine. The brief tells me not to obtain or generate licenses, so nothing was attempted.

Checked in UG973 tables: BASIC covers "AMD Kria SOM: All" (XCK26 not named) and Vitis HLS; DFX is "Not available" in BASIC and available from CORE up. Not found there: BASIC price or duration, any statement about 2026.2 specifically, what "Kria Starter Kit license ONLY" or "Vitis HLS License" cover.

Licence used for every build in this project: AMD's no-charge Vivado / Vitis BASIC node-locked licence for 2026.2. DFX (CORE tier and above) was not available.

What the missing license unlocks, per the brief's table:
- **Vivado/Vitis BASIC (free, Kria included):** C-sim, C-synthesis, implementation and bitstreams for the KV260 (T1 to T3). From 2026.1 the BASIC tier caps XSIM at 50 K instances and limits ILA.
- **CORE or higher (paid):** Dynamic Function eXchange (T4, Phase 6 DFX).

How to unlock T1/T2/T3: the user generates a free 2026.2 BASIC license from AMD's licensing page (account required), and installs it the way the AMD licensing page describes (for example with the Vivado License Manager or `XILINXD_LICENSE_FILE`). Then rerun `hls/scripts/hlsrun.py` on `hls/smoke` (and `vivado -mode batch` with `get_parts *xck26*`).

## Smart App Control (main blocker since the license was installed)

`Get-MpComputerStatus` reports `SmartAppControlState: On`. It decides per file whether unsigned code may run.
- 2026-11-24: a locally compiled test program was refused (events 3077, 3033, 3118).
- 2026-11-25, with the license installed: `vitis-run.exe`, `v++.exe` and `vivado.exe` all exit with 0xC0E90002 within 3 s. Code Integrity events 3033/3077 name the refused files: `C:\AMDDesignTools\2026.2\Vitis\lib\win64.o\xv_flowctrl.dll`, `...\Vitis\lib\win64.o\xv_isl_iostreams.dll` and `...\Vivado\lib\win64.o\xv_isl_iostreams.dll` ("did not meet the Enterprise signing level requirements"). The day before, without a license, Vivado stopped at the license check, which apparently comes before these libraries load.
- Nothing was done to get around the policy (no signing, renaming, copying or rebuilding). Options, all the user's decision: turn Smart App Control off (Windows Security, App & browser control); run the AMD tools on a Linux machine (the node-locked license is tied to this laptop's disk serial, so another machine needs its own license file); or a teammate's machine where 2026.2 already runs.
- Work that does not need the AMD tools continues: Python, and C-sim on the KV260.

## Board access

2026-11-25: the user connected their KV260 (Ethernet, same LAN) and gave the login. Checked read-only with `sw/board/probe.py` (no sudo, nothing changed): `ZynqMP KV260 revB`, Ubuntu 22.04.5, kernel 5.15.0-1062-xilinx-zynqmp, 4 Arm cores, 3.9 GB RAM, gcc/g++ 11.4, xmutil, fpgautil and dfx-mgr-client present, Kria-PYNQ not installed. Details in `env/board.yaml`. Running programs or loading bitstreams there has not been granted yet; Phase 7 is still a STOP.

Because the board runs Linux, it can run the g++ C-sim of the kernel (with the open-source ap types) without Smart App Control. Results from that are [fixed-sim], not [board].

## Degradation policy

- ML phases 1 to 4 (data, model search, specialization, quantization, bit-exact reference): full.
- Phase 5 (HLS): kernel C++ written; C-sim with g++ + open ap types (label [fixed-sim]) only where the machine allows the program to run, otherwise "not measured"; C-synthesis numbers replaced by the analytic cost model, labeled [analytic], until the license is in place.
- Phase 6: L0/L1 measured where possible on the host model, otherwise analytic/estimated; L2 analytic only.
- Phase 7/8: blocked until the license and board are available; the report says so explicitly.
