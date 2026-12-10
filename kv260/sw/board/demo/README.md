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

## Tested without the board

`g++ -DDEMO_FAKE` builds the board program with a stand-in kernel that answers each frame with the expected outputs. A run in WSL against `demo_plot.py`'s packet decoder checked the packet layout, the frame order, the live bank switch (slots 4 and 5 then match slots 6 and 7) and the `q` command; it found 0 mismatches over 6.9 million outputs. This tests the host program and the laptop side, not the kernel. Only the board run measures latency.
