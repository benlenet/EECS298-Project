# What a microscope would need for active sensing

Written for the fourth round (`PROMPT_ENSEMBLE.md`, phase E5). It lists what a lab's microscope would have to do for the
"active sensing" scheme: imaging selected neurons faster for a few seconds so their spike scale can be measured. It
also says what the simulation found, so a lab can decide whether building this is worth it.

## The scheme

- Every neuron (ROI) is imaged at 30 Hz and decoded by the deployed GRU banks.
- A scheduler picks a few neurons at a time for a **fast window**: W seconds at about 120 Hz, using at most B of the
  total neuron-time (simulated: W = 2 / 5 / 10 s, B = 2 / 5 / 10%).
- During the window a fast-rate model decodes the neuron; afterwards it returns to 30 Hz.

## Requirements on the microscope

| Requirement | Why | Value from the simulation |
|---|---|---|
| Per-ROI frame rate under software control | only the selected neurons go fast | 120 Hz for the selected ROIs, 30 Hz for the rest |
| Random-access or multi-ROI scanning (acousto-optic deflectors, or a resonant / galvo system with multi-ROI retargeting) | a raster scanner can only go faster by imaging fewer lines or a smaller field, which loses the other neurons | the other ROIs must keep their 30 Hz sampling during a window |
| Trigger latency from the host's request to the first fast frame | onset-triggered windows start after a detected rise | 0, 33 and 100 ms behaved the same; about 100 ms is tolerated |
| Window length and duty cycle | | windows of 5-10 s waste fewer windows than 2 s; budget up to 10% of neuron-time |
| Timestamped frames per ROI | the host must merge 30 Hz and 120 Hz streams of one ROI and align outputs by each bank's delay and rate | frame times with sub-frame precision |
| Same photon budget per unit time | at the same nu (noise per sqrt(Hz)) a frame at 120 Hz has twice the noise of a 30 Hz frame | the simulation kept nu fixed across rates |
| A control interface the host can drive (for example a TCP or serial command per window) | the FPGA host decides which ROI goes fast | one command per window, a few per second in total |

## What the simulation found (`EXPERIMENTS.md`, fourth round E2 and E5)

- **Faster frames did not make the spike scale measurable.** At a fixed nu, step counting at 120 Hz was no better
  than at 30 Hz (the extra noise per frame cancels the resolved steps). Even with 20 minutes of continuous fast data,
  at most about 30% of GCaMP8m / GCaMP8s neurons, and no GCaMP8f, GCaMP7f or XCaMP-Gf neurons, had a scale within 15%.
- **Knowing the scale exactly would not fix the counts.** A per-neuron gain from the true scale cut the median count
  |bias| by 19% (GCaMP8 30%), not the 50% the brief asked for.
- **Triggering.** Onset-triggered windows waste fewer windows (25-54% contain no event, against 42-83% for random
  timing) but did not calibrate more neurons.

So, with the estimators tested here, active sensing does not pay, and none of the requirements above is needed for the
deployed system. They are listed for a future estimator that does measure the scale.

## What the simulation does not model

- loss of field of view or neurons when a raster scanner speeds up;
- motion;
- the real microscope control loop (only a fixed latency was simulated);
- photobleaching and indicator saturation at higher sampling.
