# Reproducing the headline results

| Headline | Evidence | Steps |
|---|---|---|
| **r = 0.827**: median r over the 28 test cell groups at native noise, 267 ms output delay; every board output equal to the integer model's | `results/board_test.json` [board], `results/final_test.json` [fixed-sim] | 0, 1, 2, 3 |
| **57,344 neurons** at 30 Hz with **0.61 ms p99** end to end | `results/overnight/o2_board_c8.csv`, row `c8_single_paced_hybrid` (e2e_p99 614.1 us) [board] | 0, 4, 5 |
| First board version: 2.32 ms p99 at 57,344 neurons | `results/board_bench_250mhz_burst.csv` [board] | 0, 4, 5 |

Re-running step 3 uses the EXC test split again. That only reproduces the number; nothing may be tuned on it.

## 0. Environment

- **Python:** 3.12, `pip install -r env/requirements.txt` (PyTorch 2.11 with CUDA 12.8 was used; scoring also runs on the CPU, more slowly).
- **AMD tools:** Vitis HLS and Vivado 2026.2 with the Basic licence, for C-sim with AMD's headers, synthesis and bitstreams (`env/TOOLCHAIN_REPORT.md`). `ref/` tests and `hls/scripts/board_csim.py --local` need only a C++ compiler and the open-source `HLS_arbitrary_Precision_Types` headers.
- **Board:** `env/BOARD_SETUP.md`.
- **Paths.** The scripts were written for a local work folder `C:/Users/areeb/sagru-work` that holds the processed data, the checkpoints and build outputs. Adjust these:
  - `SAGRU_DATA`: the processed data folder (`ml/datasets.py`).
  - `SAGRU_WORK`: the work folder (`ml/sweep.py`, `ml/spec_run.py` and scripts built on them).
  - `SAGRU_BOARD_TEST_WORK`: the working folder of `ref/board_test.py`.
  - `SAGRU_AP_INC`: the `HLS_arbitrary_Precision_Types/include` folder (`hls/scripts/board_csim.py`, also used by `board_mutants.py`).
  - Constants with no variable to set: `CK2` and `CK3` in `ref/final_test.py`, `CK` in `ref/export_v3.py`.
- **Checkpoints:** copy `ckpt/` to `<work>/ckpt/`. It holds the float checkpoints behind every deployed bank: `phase3/S0_s0.pt` (bank 0, the generalist), `phase3/S2b_{low,mid,high}_s0.pt`, `n2/sep{2,4,6}_s0.pt` and `n1/*_all_*_s0.pt`. It also holds all Phase 2 and Phase 3 checkpoints that selection and `ref/final_test.py` compare against.

## 1. Data: CASCADE ground truth to 30 Hz inputs and σ = 50 ms targets

1. Get the CASCADE repository (`github.com/HelmchenLabSoftware/Cascade`), commit `5c5ccef3`, folder `Ground_truth` (GPL-3.0; not redistributed here).
2. `python data/preprocess.py --gt <Cascade>/Ground_truth --out <work>/processed --splits data/splits.json`
   - ΔF/F resampled to 30 Hz;
   - targets: spike rates smoothed with a Gaussian of σ = 50 ms;
   - `manifest.json`, with the split of every recording.

   The datasets, indicators and native noise levels are listed in `data/DATASETS.md` (written by `data/make_datasets_md.py`).
3. Used only by later rounds:
   - `data/preprocess_rates.py`: 60 Hz, 120 Hz and native rate (fourth round);
   - `data/preprocess_extras.py`: F₀ and neuropil traces;
   - `data/audit_fields.py`: physics run.

## 2. The test split

- `data/splits.json`: all 188 EXC cell groups (`<dataset>:<neuron>`) with their split; 70/15/15 by cell group within each dataset, seed 20261124. 132 train, 28 validation, 28 test.
- `data/test_cell_groups.txt`: the 28 test cell groups as a plain list (119 recordings once processed).

## 3. Accuracy, r = 0.827

- **[fixed-sim]** `python ref/final_test.py` -> `results/final_test.json`.
  - It evaluates the deployed model, bank 0, in float and through the bit-exact integer model on the test split: native noise and ν = 2, 4, 6, 8 with five noise seeds each (`ml/eval.py`, `ml/metrics.py`).
  - It asserts that the integer model's parameters equal the kernel's bank-0 payload in `ref/golden/`.
  - **Rerun on Dec 9, 2026** (desktop, CPU only, CASCADE `5c5ccef`, `SAGRU_CKPT` = this folder's `ckpt/`): `results/final_test_rerun_cpu.json`. The deployed model, float and fixed point, matches `results/final_test.json` exactly in every field, so r = 0.827 is reproduced.
  - **The added noise depends on the device.** `ml/metrics.py` draws it with `torch.Generator(device=...)`, and CUDA and CPU generators give different numbers for the same seed. The deployed model always runs on the CPU. The finalists and the CNN run on CUDA when it is present, as in the recorded file. On a CPU-only machine their native-noise results agree within 0.00001, but their ν = 2–8 results move by up to 0.016 (the CNN at ν = 8: 0.615 recorded on CUDA, 0.599 on the CPU noise the deployed model also sees). Compare models at ν > 0 only on the same device.
  - `ref/final_test.py` now names the CNN reference (`CNN_REF = 903f0f0b8a35.pt`). It used to take the newest CNN checkpoint by file time, which a git checkout changes.
- **[board]** `python ref/board_test.py export`, then `run-board` (needs `KRIA_PW` and a loaded bitstream), then `score` -> `results/board_test.json`.
  - `export` records every evaluation batch as int16.
  - `run-board` streams the batches through the FPGA with `sagru_host stream`.
  - `score` checks every board output against the integer model and scores the board's outputs.
  - The recorded run used the burst C = 4 bitstream. The v3 bitstream's register map is a superset, so `sagru_host` runs on it unchanged.

## 4. Bitstreams

Use the measured bitstreams in `hw/builds/`, or rebuild them with the exact sources and commands in `hw/builds/README.md`.

| Build | Bitstream md5 | Use |
|---|---|---|
| `hw/builds/v3a_c8_250mhz/` | `40be675ede410625a7b61e96276f8d0e` | 0.61 ms |
| `hw/builds/k1_c4_burst_250mhz/` | `d789a46808f65a55b4d25c53ac575ebc` | 2.32 ms and the board's r = 0.827 |

Install on a board set up as in `env/BOARD_SETUP.md`:

1. **First time only.** Create `/lib/firmware/xilinx/sagru/` with the burst build's `sagru.bit.bin`, `sagru.dtbo` and `shell.json`. Copy `sw/board/sagru_host.cpp`, `sw/board/sagru_host2.cpp` and the golden vectors (`ref/golden/txt_<tag>/*.txt`, flat) to `~/sagru/host/` and `~/sagru/host/golden/`.
2. `KRIA_PW=... python sw/board/deploy.py`
   - builds and loads u-dma-buf;
   - loads the app;
   - replays the golden stream bit-exactly (must print `BOARD RESULT PASS`).
3. For the 0.61 ms result: `KRIA_PW=... python sw/board/deploy_v3.py --bit hw/builds/v3a_c8_250mhz/sagru.bit.bin --mhz 250`
   - keeps a backup of the app folder;
   - installs the bitstream and compiles the v3 overlay on the board;
   - checks every earlier golden tag bit-exactly with the unchanged first host program.
   - `--restore` puts the backup back.

## 5. Timing

Run on the board in `~/sagru/host/`.

**0.61 ms at 57,344 neurons** (v3 C = 8 bitstream loaded):

```
g++ -O3 -std=c++17 -o sagru_host2 sagru_host2.cpp -lpthread
sudo taskset -c 3 chrt -f 50 ./sagru_host2 prof 0xA0000000 golden h16d8relu_w12h12 57344 900 1 c8_single_paced_hybrid hdr=1,cfg=o1,v3=1,cyc=2
```

- **The run:** 57,344 neurons, 900 frames paced at 30 Hz, the host configuration kept in the overnight run (`cfg=o1`: mixed buffer mapping, sleep-then-poll wait), kernel v3 registers, 2 cycles per neuron.
- **Output:** one CSV row in the format of `results/overnight/o2_board_c8.csv`. `e2e_p50` and `e2e_p99` are the end-to-end times in µs (write inputs, run the kernel, read outputs).
- **Checking:** every output of the first pass over the traces is checked against the golden outputs (`mismatches` must be 0).
- **The other rows** of `o2_board_c8.csv` and `o1_host.csv` use the same program with the options named in their labels (`sagru_host2.cpp`, usage comment).

**2.32 ms, first board version** (burst C = 4 bitstream loaded): `KRIA_PW=... python sw/board/run_board_bench.py --label 250mhz_burst --rt` -> `results/board_bench_250mhz_burst.csv`.

## 6. Retraining the deployed model

1. **Phase 2, model search:**
   - `python ml/sweep.py gpu`, then `python ml/sweep.py final_gpu` (finalists, seeds 0 to 2) -> `<work>/ckpt/phase2/`.
   - Re-evaluation with five noise seeds: `python ml/eval.py coarse|final <out.jsonl>`.
   - Selection: `EXPERIMENTS.md`, Phase 2 entries; design report section 2.
2. **Phase 3, the generalist and the noise-level banks:**
   - `python ml/spec_run.py base <seed>` (S0, S1, S3) and `python ml/spec_run.py shared <seed>` (S2) -> `<work>/ckpt/phase3/`.
   - Switching and policies: `python ml/switch.py <family> <seed>`, `python ml/policy.py <family> <seed>`.
3. **Phase 4, quantization and export:**
   - `python ref/ptq.py <ckpt> --tag ...`;
   - `python ref/export_golden.py h16d8relu_w12h12 "w12,h12" S0_s0.pt S2b_low_s0.pt S2b_mid_s0.pt S2b_high_s0.pt` -> `ref/golden/h16d8relu_w12h12*` and `hls/src/generated/banks_h16d8relu_w12h12.h`.
4. **The eight-bank v3 golden set:** `python ref/export_v3.py h16d8relu_w12h12_v3`.

Exact grids and the order of every step are in the design report's section 17 and in `EXPERIMENTS.md` (the lab notebook).
