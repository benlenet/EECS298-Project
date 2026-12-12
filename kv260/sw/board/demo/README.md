# Live demo: spike inference on the KV260, frame by frame

The board replays real held-out CASCADE recordings through all 57,344 neuron slots at a paced 30 Hz, checks every output of every frame against the bit-exact integer model, and streams each frame's latency and the outputs of eight showcase neurons to a laptop, which plots them live.

| File | Runs on | Does |
|---|---|---|
| `export_demo.py` | laptop | Picks the recordings, quantizes them like the golden vectors, computes every slot's expected output with `ref/fixed_gru.py`, and checks both bank payloads against the bank library |
| `sagru_demo.cpp` | board | Paced 30 Hz replay on the v3 bitstream; one UDP packet per frame; live bank switch on command |
| `demo_plot.py` | laptop | Live plot. `--sim` replays the expected outputs with no board (labelled SIMULATION on screen) |

## What is on screen

- **Four EXC test cells** (the generalist never trained on them): ΔF/F, the ground-truth spike rate, and the FPGA's rate shifted back by the 267 ms output delay.
- **Two GCaMP8 cells** (DS30–32), each run on two slots at once: the generalist (bank 0) and the GCaMP8 bank (bank 1). Press `b` to move the generalist slots onto the GCaMP8 bank between two frames with one `SET_BANKMAP` call. No frame is lost and every hidden state is kept.
- **Side panel:** end-to-end latency p50 / p99 over the last 300 frames, the kernel time, and the running count of checked outputs and mismatches.

The showcase cells are the most active ones with at least 60 s of recording, one recording per cell, picked by rule and not by result. The GCaMP8 bank was trained on all GCaMP8 datasets, these cells included, so the demo shows what the bank does, not its held-out accuracy. That accuracy is the paper's leave-one-dataset-out result (median r 0.912). The screen says so.

## Run it

**1. Laptop: export** (needs the processed 30 Hz data; `REPRODUCE.md` step 1):
```
SAGRU_DATA=<work>/processed python sw/board/demo/export_demo.py --out <work>/demo
```
This writes about 6 MB: `demo_meta.txt`, `demo_x.bin`, `demo_y.bin`, `demo_slots.bin`, `demo_payload.txt` (for the board) and `demo_view.npz` (for the laptop).

**2. Check the laptop side without the board:**
```
python sw/board/demo/demo_plot.py <work>/demo --sim
```

**3. Board.** Load the v3 bitstream first (`REPRODUCE.md` step 4, `deploy_v3.py`). Then:
```
python sw/board/remote.py put <work>/demo ~/sagru/demo
python sw/board/remote.py put sw/board/demo/sagru_demo.cpp ~/sagru/demo/sagru_demo.cpp
python sw/board/remote.py run "cd ~/sagru/demo && g++ -O3 -std=c++17 -o sagru_demo sagru_demo.cpp"
```

**4. Start the plot on the laptop, then the replay on the board** (the laptop and the board on the same network; allow UDP 5005 in through the laptop's firewall):
```
python sw/board/demo/demo_plot.py <work>/demo --board <board ip>
ssh ubuntu@kria "cd ~/sagru/demo && sudo taskset -c 3 chrt -f 50 ./sagru_demo 0xA0000000 . <laptop ip> 5005"
```
Keys in the plot window: `b` switches the bank, `q` stops both programs. The board program prints p50 / p99 of every phase and the check totals when it stops, and writes `demo_log.csv` with one row per frame.

**5. Record:** use a screen recorder on the live window. `--save demo.mp4` also works, but it renders slower than 30 Hz, so the latency panel stays correct while the traces lag. A screen capture of the live window is the better recording.

## CPU version, for comparison with the board recording

The same replay, computed on the computer running the plot: all 57,344 slots, the same held-out recordings, inputs and banks, paced at 30 Hz, one packet per frame to the same plot window. Record it the same way as the board, so the two recordings can be shown side by side.

| File | Does |
|---|---|
| `export_demo_cpu.py` | Adds the float weights of both banks and the float64 reference outputs to the demo folder; checks that bank 0 is the model of the paper's CPU baselines (`sw/baselines/bench_model.npz`) |
| `sagru_demo_cpu.cpp` | Paced 30 Hz replay on the CPU with the paper's CPU baseline arithmetic (`gru_cpu.cpp`: float32, libm, OpenMP over neurons); checks every output against the float64 reference |
| `demo_plot.py --cpu` | Starts `sagru_demo_cpu` in the demo folder, plots it, stops it with the window |

What differs from the board on screen:
- **Arithmetic:** float32, not the 12-bit kernel. Checked against float64, with a tolerance of 1e-3 spikes per frame, as `gru_cpu.cpp` is, not bit for bit. Over the 565 source recordings, float and 12-bit outputs agree with r 0.998.
- **Side panel:** adds the thread count, the share of the 33.3 ms frame used, late frames (finished more than 33.3 ms after they were due) and dropped frames (could not start because the CPU was more than a frame behind).
- **Key `t`:** cycles the thread count (all, 8, 4, 2, 1), so the recording can show where a CPU stops keeping up.
- **Plot location:** the plot runs on the same CPU, while for the board it runs on the laptop. In our test the plot moved the CPU's p99 by less than 0.1 ms.

Run (Windows, MinGW-w64 g++; on Linux drop the two libraries and the `.exe`):
```
SAGRU_DATA=<work>/processed python sw/board/demo/export_demo.py --out <work>/demo        # if not done yet
python sw/board/demo/export_demo_cpu.py <work>/demo
g++ -O3 -march=native -std=c++17 -fopenmp sw/board/demo/sagru_demo_cpu.cpp -o <work>/demo/sagru_demo_cpu.exe -lws2_32 -lwinmm
python sw/board/demo/demo_plot.py <work>/demo --cpu [--threads T] [--neurons N]
```
`--neurons` above 57,344 repeats the non-showcase slots, to show how far the CPU scales. `sagru_demo_cpu` writes `demo_cpu_log.csv` (one row per frame) in the demo folder and prints p50 / p99 of every phase at exit.

Measured on an AMD Ryzen 7 7800X3D (8 cores, 16 threads), 57,344 neurons, paced 30 Hz, no plot [desktop]:

| Threads | e2e p50 | e2e p99 | Late frames |
|---|---|---|---|
| 16 | 3.72 ms | 4.69 ms | 0 of 1,900 |
| 8 | 4.38 ms | 5.45 ms | 0 of 150 |
| 4 | 7.09 ms | 9.76 ms | 0 of 150 |
| 2 | 12.1 ms | 16.6 ms | 0 of 150 |
| 1 | 23.1 ms | 27.2 ms | 13 of 150 |

The 16-thread run checked 108,953,600 outputs (one full pass and a replay) with 0 mismatches and a largest error of 6.0e-6 spikes per frame. The board figure to compare with is 0.586 ms p50 / 0.614 ms p99 (kernel v3, paper Section 5.3).

## Tested without the board

`g++ -DDEMO_FAKE` builds the board program with a stand-in kernel that answers each frame with the expected outputs. A run in WSL against `demo_plot.py`'s packet decoder checked the packet layout, the frame order, the live bank switch (slots 4 and 5 then match slots 6 and 7) and the `q` command; it found 0 mismatches over 6.9 million outputs. This tests the host program and the laptop side, not the kernel. Only the board run measures latency.
