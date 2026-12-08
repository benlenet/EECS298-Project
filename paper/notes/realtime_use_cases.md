# Real-time use cases for calcium imaging

Feeds the paper's introduction (why spike inference must run in real time and causally), related work, and two decisions: which CASCADE datasets to train and test on, and how large an output delay D the model may use. Keys refer to [refs.bib](../refs.bib).

Items marked † came from a summary of the paper, not its text: check them before citing.

## Experiments that need calcium signals in real time

| Use | Key | Indicator | Imaging | What drove the loop |
|---|---|---|---|---|
| Brain–computer interface: mice move an auditory cursor with two neuron ensembles | clancy2014cabmi | GCaMP6f (AAV), mouse cortex L2/3 | Two-photon, 7.23 Hz | Mean ΔF/F per ensemble, 200 ms bins, moving average of the last 3 points |
| Brain–computer interface with artificial feedback: one M1 neuron's activity drives optogenetic stimulation of S1 | prsa2017feedback | GCaMP6f, mouse M1 L2/3 | Two-photon, 29.57 Hz, averaged in blocks of 6 frames (≈ 0.2 s) | ΔF/F of one ROI turned "directly into a rate code"; reward above a threshold. "The total median time delay between frame completion and feedback generation was uniformly distributed between 19.2 ms and 219.2 ms" (STAR Methods). The stage medians sum to 19.2 ms; the extra 200 ms is presumably the 6-frame block (our reading, not stated) |
| Closed-loop optogenetics: clamp a neuron's activity, boost weak sensory responses | zhang2018closedloop | GCaMP6s ("higher reliability in reporting spikes"); GCaMP6f "to maximize the speed of the feedback loop" | Two-photon, 30 Hz, mouse L2/3 | ROI ΔF/F against thresholds (30/50/80 % ΔF/F). Patch-clamp showed the calcium clamp "reflected clamping of the average spike rate" |
| Optical brain–computer interface in monkeys: decode reach direction | trautmann2021optbci | GCaMP6f, macaque PMd/M1 dendrites | Two-photon, 30.3 Hz; "total processing time after frame acquisition was less than 15 ms" (not end to end; no end-to-end delay given) | Raw pixels (no ROIs), pixel-wise MMSE against per-target template frames; a discrete target classifier, not a cursor. Slow indicator kinetics appear only as a point from earlier simulation studies, not as a limit the authors measured |
| Survey of two-photon closed loops and BMIs | hira2024closedloop | GCaMP6f, G-CaMP7; points to jGCaMP8f as the fast sensor | 3–30 Hz in the studies reviewed | See latency below |

The common setting is **GCaMP (mostly 6f) in mouse or monkey cortex, in vivo, about 30 Hz**. Every loop above is driven by ΔF/F or raw pixels, not by inferred spikes.

## Latency limits (hira2024closedloop)

- About **100 ms** of feedback for control of one's own movements (supervised learning with an internal model); about **1 s** for reinforcement learning.
- Two-photon BMIs at the time of the review: 3–30 Hz imaging with "a delay of about 30 to 300 ms", plus "about 100 ms from neural activity for the calcium concentration to reach a threshold"; 200–500 ms in total.
- "To shorten the feedback time, it is necessary to develop sensors with faster kinetics and speedy image processing algorithms." jGCaMP8f reaches half of its peak about 2 ms after a spike.

For our output delay D: D = 3 frames (100 ms) fits the internal-model limit; D up to 30 frames (1 s) fits reinforcement-learning experiments.

The presented model, SA-GRU ([kv260/](../../kv260/)), uses D = 8 frames (267 ms). That fits reinforcement-learning loops and lies within the 200–500 ms total of the two-photon BMIs above, but not the 100 ms internal-model limit; the paper should motivate it from the first two.

## Prior real-time processing systems

| System | Key | What it does | How we differ |
|---|---|---|---|
| DeCalciOn | chen2023decalcion | Ultra96 board (Zynq UltraScale+ MPSoC). FPGA does motion correction, enhancement and trace extraction for up to 1024 ROIs. A linear classifier on the Arm core (FreeRTOS) decodes position or behaviour. One-photon miniscope, ≈ 20 Hz, GCaMP7s, rat CA1 and OFC. Open source. | It has a "real-time spike inference engine": a frame difference above 2.5 SD counts as a spike. **Its position decoding was more accurate from raw calcium traces than from those inferred spikes.** It has no trained inference model and no ground-truth accuracy. |
| FPGA calcium decoding | chen2022fpgadecode | Same group. 300 MHz FPGA pipeline; trace extraction 589 µs for 760 contours; CNN, ANN and spiking-network decoders; decoding "is required to be causal" | Decodes behaviour from traces; no spike inference |
| OASIS | friedrich2017oasis | Online AR(1)/AR(2) deconvolution. "Real-time simultaneous deconvolution of O(10^5) traces … on a laptop". Lag is data-dependent (backtracks to the last spike); a few frames are enough at moderate SNR † | Model-based, not trained on ground truth. **This is the causal baseline we must beat on accuracy**: it already meets real-time throughput on a CPU. |
| OnACID / CaImAn | giovannucci2017onacid | Streaming motion correction, source extraction and deconvolution, "hundreds of cells in real time" | Software pipeline; our kernel would replace its deconvolution step |

## What this means for the paper

1. **Motivation.** The closed-loop studies justify a causal model with bounded latency. The paper must also answer DeCalciOn's finding that raw traces decoded better than its inferred spikes. Our answers: (a) a trained model, not a threshold; (b) spike rate is the quantity the loops are trying to act on (Prsa's rate code, Zhang's patch-clamp check); (c) every result reports the raw-ΔF/F baseline next to the model, per noise bin, so the gain is measured rather than assumed.
2. **Baselines.** OASIS as the causal model-based baseline, for both accuracy and CPU throughput. CASCADE (non-causal, about 1 s lookahead) as context only.
3. **Novelty.** No prior system found runs trained spike inference for many neurons in real time on an FPGA. DeCalciOn is the closest prior work: same chip family, real-time framing, and a crude spike-inference engine.

## Decision: which calcium imaging data to use

**Decided Nov 23:** train and test on the `gcamp-cortex` preset in [data/pipeline.py](../../data/pipeline.py), the pipeline's default (`python -m data.pipeline`). Test is the whole of DS10 (GCaMP6f, the studies' main indicator) and DS32 (GCaMP8s), chosen for even noise bins; the output delay is D = 3 frames (100 ms). It contains GCaMP indicators in mouse cortex, in vivo, excitatory neurons only: the setting of every closed-loop study above.

| Group | CASCADE datasets | Neurons | Median ΔF/F lag behind spikes | In the preset? | Why |
|---|---|---|---|---|---|
| GCaMP6f, mouse V1 | DS09–DS11 | 59 | 200–267 ms | Yes | The indicator of Clancy, Prsa, Trautmann and Zhang's fast loop |
| GCaMP6s, mouse V1 | DS12–DS16 | 57 | 317–800 ms | Yes | Zhang's main indicator; DeCalciOn uses GCaMP7s |
| GCaMP7f, mouse V1 | DS29 | 22 | 200 ms | Yes | Hira's G-CaMP7 |
| GCaMP8f/m/s, mouse V1 | DS30–DS32 | 117 | 133–233 ms | Yes | The fast sensors the review and Zhang point to; largest datasets |
| Synthetic dyes (OGB-1, Cal-520; mouse and zebrafish) | DS01–DS05, DS22, DS23 | 77 | 200–383 ms | No | Loaded acutely; the BMI studies train animals over days with expressed indicators |
| GCaMP6f, zebrafish | DS06–DS08 | 27 | 400–833 ms | No | No closed-loop study above |
| Red and other indicators (R-CaMP, jRCaMP1a, jGECO1a, XCaMP-Gf, GCaMP5k) | DS17–DS21, DS28 | 50 | 167–667 ms | No | Not used by the studies above; could be added to training later |
| Interneurons in brain slices (PV, SST, VIP) | DS24–DS26 | 41 | 267–1267 ms | No | Recorded in vitro (file names `…Vitro…_PuffKCl…`) |
| Interneurons in vivo | DS27, DS33 | 21 | 267–400 ms | No | Few neurons. CASCADE's excitatory models exclude interneurons, and Clancy excluded fast-spiking cells |
| Spinal cord | DS40, DS41 | 44 | 900–1167 ms | No | No closed-loop use found; longest lags |

Result of the build: 254 neurons (159 train / 34 val / 61 test); input scale 0.79. Test noise bins are 21 low / 21 medium / 19 high. DS10 + DS13 was tried first and gave 37 / 9 / 3, because the GCaMP6 datasets are mostly low-noise and the high-noise neurons sit in DS29–DS32. One DS32 neuron (`jGCaMP8s_472182_7`, ΔF/F up to ≈ 460) is excluded: it alone moved the input scale from 0.73 to 2.44.

Consequences:

- **The delay D can be smaller.** The preset's lags are 133–800 ms, against up to 1.27 s for all datasets. GCaMP6s (DS14–DS16) is the slow end, so D = 3 frames leaves GCaMP6s neurons the most to guess.
- **The claim narrows.** Results are for GCaMP in mouse cortex. The all-dataset build stays available as a generalization check.
- **Training data:** the preset only (decided Nov 23), not all 35 datasets.
