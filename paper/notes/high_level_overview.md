Project overview: GRU-based FPGA acceleration for calcium-imaging spike inference
The problem
Neuroscientists record brain activity by imaging fluorescent calcium indicators. When a neuron fires, calcium rushes in and the cell glows a little brighter. The camera records brightness over time, but what scientists actually want is when the neuron spiked. Turning fluorescence into spike rates is called spike inference. It's usually done offline on a GPU or CPU. This project tries to do it in real time, for many neurons at once, on a small FPGA board.

The approach
Model: A small causal GRU neural network takes one fluorescence sample per neuron per camera frame and outputs that neuron's current spike rate. Layout: input → GRU(H) → Linear → ReLU. At H = 32 that's 3,393 parameters.
Hardware: The model is written as a fixed-point HLS kernel for the AMD Kria KV260. One kernel interleaves thousands of neurons. All neurons share the same weights, and each neuron's hidden state stays in on-chip memory between frames.
Research question: Can the board return every neuron's spike rate within [L] µs of each frame at 1,000 neurons, with [Y] correlation against ground truth, with lower per-frame latency than the same model on a desktop CPU and on the board's own Arm cores? (Changed Nov 23 from a neuron-count claim: OASIS and the desktop GRU already serve far more neurons per frame than the board can store.) X and Y get filled in at Step 8.
Answer (Dec 7, presented model SA-GRU in kv260/, measured on the board): 0.61 ms p99 per frame end to end at 57,344 neurons, median r 0.827 on its test split at a 267 ms output delay. The Nov 23 caveat still applies to a neuron-count claim: the paper's comparison is per-frame latency and energy. In whole-frame batches the laptop GPU is faster (72 µs against 488 µs); with inputs streaming in during the frame the FPGA answers 12.1 µs after the last chunk against 44.7 µs (kv260/report/GPU_REPORT.md).
The project has to back up three claims (ROADMAP.md):

Claim	Evidence
A compact causal GRU predicts spike rates well	Pearson correlation on held-out neurons, per noise bin (Steps 2–3)
Fixed-point hardware keeps that accuracy	Float → fixed correlation drop; bit-exact simulation and board outputs (Steps 4–5)
The kernel serves X neurons in real time	Neurons per 33.3 ms frame, resources used, speed-up over CPU and Arm (Steps 6–8)
Step 2.5 (current side track): this step checks whether a cheaper recurrent cell (MGU, Li-GRU, minGRU or MiRU) beats the GRU in hardware speed without losing accuracy. A cell gets picked by Mon Nov 30 (moved from Nov 23). If its kernel doesn't pass co-simulation by Fri Dec 4, the GRU ships instead.

Where things stand:

Done: the data pipeline and training code have run end to end, but only on synthetic files so far, not the real data. The HLS kernel passes C simulation and co-simulation using random weights.
Not started: the board integration (block design) and the C++ CPU baseline.
Key terms
Neuroscience and data
Calcium imaging: recording neuron activity with a microscope camera by watching fluorescent calcium indicators. When a neuron spikes, its calcium level rises and it glows brighter.
ΔF/F: the change in fluorescence relative to baseline, (F − F₀)/F₀. This is the model's only input, one number per neuron per frame.
Spike / action potential (AP): a neuron's electrical "firing" event. This is the ground truth the model learns to predict.
Spike rate: spikes binned onto the 30 Hz grid and smoothed with a Gaussian (σ = 0.2 s), in Hz. This is the model's output target.
CASCADE: the public ground-truth database from Rupprecht et al. (2021). It has neurons recorded with both imaging and electrophysiology, so true spike times are known. It's also the name of their (non-causal) spike-inference method.
Noise bin: each neuron is labeled low, medium or high noise using CASCADE's noise metric, with the cut-offs at terciles. Accuracy is reported per bin.
30 Hz / frame: the imaging rate. Every trace is resampled to 30 Hz, which leaves a 33.3 ms budget per frame to update every neuron.
Split by neuron (70/15/15): train, validation and test sets contain different neurons, so test accuracy measures how well the model handles neurons it has never seen.
Pearson correlation: the accuracy metric, comparing the predicted spike rate against the ground-truth rate. 1.0 is a perfect match.
Model
RNN (recurrent neural network): a network with a hidden state h that carries memory from one time step to the next.
GRU (Gated Recurrent Unit): an RNN cell with an update gate and a reset gate that control what it remembers. It needs 3H² matrix multiply-accumulates (MACs) per step, plus σ and tanh.
Causal: the model only uses past and present samples, never future ones, which real-time use requires. CASCADE looks at future frames, so its numbers serve only as context.
H (hidden size): the size of the hidden state. The sweep tries H ∈ {8, 16, 32, 64}.
Accuracy knee: the smallest H after which a larger model barely improves accuracy. It's used to pick H.
Candidate cells (Step 2.5): cheaper GRU variants.
MGU: one gate, 2H² MACs.
Li-GRU: no reset gate, uses a clipped ReLU, 2H² MACs.
minGRU: gates don't depend on h(t−1), so it's mostly element-wise.
MiRU: about H² MACs.
RGRU: fixed random recurrent weights. It appears only as a training ablation, not in hardware.
Hardware
FPGA: a reconfigurable chip where you build a custom circuit instead of running instructions.
AMD Kria KV260 / K26: the target board, built on the Zynq UltraScale+ MPSoC (part xck26-sfvc784-2LV-c). It combines FPGA fabric with Arm Cortex-A53 CPU cores.
HLS (high-level synthesis): writing hardware in C++ that the tool (Vitis HLS 2026.2) turns into a circuit.
Fixed point / ap_fixed: integers with an implied binary point, used in place of floating point, which is expensive on an FPGA. Quantization is the conversion from float to fixed point. The hypothesis is that a 16-bit format loses less than 0.01 correlation.
LUT activation / PWL: σ and tanh computed by table lookup or a piecewise-linear approximation, because computing them exactly is costly in hardware. "LUT" also names the FPGA's basic logic element.
DSP (DSP48E2): a dedicated multiply-accumulate block. The K26 has 1,248.
BRAM / URAM: on-chip memory blocks, about 23.6 Mb in total. Hidden state takes N × H × W bits, so memory, not compute, may cap the number of neurons.
Interleaving neurons: the kernel processes neuron 1, then 2, and so on through N. One neuron's next step isn't needed until the next frame, so there's no waiting on the recurrence. Cost depends on total MACs, not on the length of the recurrent path.
II (initiation interval): cycles between starting successive loop iterations. II = 1 means a new iteration starts every cycle.
Cycles per neuron-step: currently 16 at the chosen H = 16, with neurons interleaved through one pipeline (42 before interleaving; Vitis 2026.2 estimates). At 250 MHz that is 64 µs per frame for 1,000 neurons, and the compute could handle about 520k neurons per frame, so the 1,024-neuron state memory is the real limit for now.
N_max: the most neurons the design can serve within 33.3 ms.
Bit-exact reference: a plain C++ model (gru_ref.h) whose output must match the hardware bit for bit. It's the source of truth.
C-sim / co-sim: C simulation runs the C++ code. C/RTL co-simulation runs the generated hardware description against the same test vectors. "0 mismatches" means the two agree exactly.
AXI-Stream / AXI-Lite / m_axi / DMA: the on-chip buses linking the Arm cores and the kernel.
AXI-Stream: carries the samples.
AXI-Lite: carries control registers.
m_axi: loads the weights from DDR memory.
DMA: moves each frame between memory and the kernel.
PYNQ: a Python framework for driving the FPGA from the board's Arm cores (host/).
Step 2.5 evaluation
Speed-up S = T_GRU / T_cell: kernel cycles per frame for the GRU divided by those for the candidate cell.
Iso-DSP: both designs are compared with the same DSP budget.
Accuracy-matched: each cell is compared at its smallest H that passes the accuracy bar, not at the same H as the GRU.
Screens S1–S5: checks run from cheapest to most expensive.
S1: count operations.
S2: a bound model for compute, lookup ports, memory ports and fixed overhead.
S3: a small HLS kernel per cell.
S4: a sweep of DSP budgets.
S5: re-rank using each cell's accuracy-matched H.
Winner rule: a cell must be within 0.01 correlation of the GRU in every noise bin. Among the cells that pass, the largest S wins.
Pareto plot (Step 6): the trade-off curve of per-frame latency against DSPs used, for choosing the final design.