# Presentation video: SA-GRU on the KV260 against the RTX 5080 Laptop GPU

![Still from the video](sagru_fpga_vs_rtx5080_demo_still.png)

[`sagru_fpga_vs_rtx5080_demo.mp4`](sagru_fpga_vs_rtx5080_demo.mp4) is 61 s at 1080p and 30 fps.

## What it shows

**The streaming case, where the FPGA is faster.** Each 33.3 ms frame of 57,344 neurons arrives in 64 chunks, and each platform processes the chunks as they arrive. The timer runs from the last chunk until all 57,344 outputs are ready.

1. **45 s at real speed**, in the style of the live demo window (`sw/board/demo/demo_plot.py`):
   - **The six showcase cells** of that demo, with the live bank switch of the two GCaMP8 cells at 15, 25 and 35 s.
   - **Two stats panels, FPGA and GPU:** this frame, p50 and p99 over the last 10 s, the worst frame so far, and frames over 100 µs.
   - **A strip of every frame's time** for both platforms.
2. **Two frames in slow motion:** a median frame (12.1 against 44.7 µs) and a 99th-percentile frame (13.4 against 351 µs).
3. **A closing card with the measured numbers.** It also states that for whole frames delivered at once the GPU is faster (72 against 488 µs back to back).

## What is measured and what is simulated

- **The outputs are real.** They are the bit-exact integer-model outputs that the FPGA computes, from `sw/board/demo/export_demo.py`. The GPU's float32 outputs match them within 0.001.
- **The per-frame times are simulated** from measured statistics, because the board is under repair; the video says so on screen.
  - **Measurements:** three runs of 3,000 paced frames per platform, 2026-11-30. FPGA: `results/gpu/g1_c8v.csv`, rows `c8v_v_m2_r*`, k = 64. GPU: `results/gpu/g5_m2.csv`, n = 57,344, k = 64. See `report/GPU_REPORT.md`, M2.
  - **Sampling:** each frame's time is drawn by stratified sampling from a distribution that matches each platform's measured median, 99th percentile and maximum. For the GPU the mean is matched as well.
  - **One assumption:** the FPGA's shape between its median and its 99th percentile, a spread of 1.3 µs.
  - **Over the 45 s,** the simulated times come out at FPGA p50 12.1 µs and p99 13.4 µs, and GPU p50 44.7 µs and p99 348.7 µs (351 µs measured).

## Regenerating it

```
SAGRU_DATA=<work>/processed python sw/board/demo/export_demo.py --out <work>/demo
pip install imageio imageio-ffmpeg
python report/figures/stream_demo_video.py --demo <work>/demo --out <file>.mp4 [--stills]
```

`report/figures/stream_video.py` makes an earlier, dark-themed version of the same comparison and holds the timing model both scripts use.
