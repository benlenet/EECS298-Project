"""Step 2.5 screens S1 (op counts) and S2 (bounds): predicted HLS speed-up of each cell over the GRU.

    python -m screen.cost_model                                   # equal-H table, H in {8, 16, 32, 64}
    python -m screen.cost_model --gru-hidden 32 --cell-hidden miru=16 mgu=24   # accuracy-matched (S5)

Model of one neuron-step (equations in train/model.py):

  * S1 counts matrix MACs (H x H products), vector MACs (input projections, element-wise gating,
    output head), sigmoid/tanh lookups, state words and weights.
  * S2 bounds the cycles per neuron-step by
        compute     = MACs / multiplier lanes (iso-DSP: the GRU's lane count)
        nonlinear   = lookups / LUT ports
        state_port  = state bits / (state memory banks x port width); each bank reads h(t-1) on one
                      port while the other writes h(t), and banks come from capacity (URAM blocks)
        weight_port = every stored weight read once / weight bandwidth (only if --weight-bw-bits is
                      given; by default weights are fully partitioned and this never binds)
    II = ceil(largest bound). Frame time is N * II + depth with neurons interleaved, or
    N * (II + depth) when neurons run one after another (the current kernel).

Hardware.calibrated(H) sets the lane count so the GRU runs one gate row per cycle (II = H),
which is what the current kernel's ROW loop does; depth defaults to that kernel's 57 - 32 cycles.
Every number here is a prediction to rank cells; S3/S4 replace it with HLS reports.
"""

import argparse
import csv
import dataclasses
import math
from pathlib import Path

SCREEN_CELLS = ("gru", "rgru", "mgu", "ligru", "mingru", "miru")

BRAM36_BITS = 36 * 1024
URAM_BITS = 288 * 1024


@dataclasses.dataclass(frozen=True)
class Costs:
    mat_macs: int        # H x H matrix-vector products
    vec_macs: int        # input projections, element-wise gating, output head
    nonlin: int          # sigmoid / tanh lookups (clip and ReLU are free)
    state_words: int     # hidden-state words per neuron
    n_weights: int       # parameters, output head included (= SpikeRNN.n_params; MiRU with fixed lambda, beta)
    stored_weights: int  # weights kept in memory (RGRU regenerates its recurrent ones)

    @property
    def macs(self):
        return self.mat_macs + self.vec_macs


def costs(cell, H):
    """S1: operation counts per neuron-step at hidden size H."""
    head = H + 1
    if cell in ("gru", "rgru"):
        # 3H input projections, H for r * (U_n h), H for the z blend, H for the output head
        c = dict(mat_macs=3 * H * H, vec_macs=6 * H, nonlin=3 * H, state_words=H,
                 n_weights=3 * H * H + 9 * H + head)
        stored = c["n_weights"] - (3 * H * H if cell == "rgru" else 0)
    elif cell == "mgu":   # 2H input, H for f * h, H blend, H head
        c = dict(mat_macs=2 * H * H, vec_macs=5 * H, nonlin=2 * H, state_words=H, n_weights=2 * H * H + 4 * H + head)
    elif cell == "ligru":   # 2H input, H blend, H head; the clipped ReLU needs no lookup
        c = dict(mat_macs=2 * H * H, vec_macs=4 * H, nonlin=H, state_words=H, n_weights=2 * H * H + 4 * H + head)
    elif cell == "mingru":   # layer 1: 2H input + H blend; layer 2: H blend (its input projection is the matrix); H head
        c = dict(mat_macs=2 * H * H, vec_macs=5 * H, nonlin=2 * H, state_words=2 * H, n_weights=2 * H * H + 6 * H + head)
    elif cell == "miru":   # H input, H lambda blend, H head; beta folds into U
        c = dict(mat_macs=H * H, vec_macs=3 * H, nonlin=H, state_words=H, n_weights=H * H + 2 * H + head)
    else:
        raise ValueError(f"unknown cell {cell!r}; choose from {SCREEN_CELLS}")
    return Costs(**c, stored_weights=c["n_weights"] if cell not in ("gru", "rgru") else stored)


@dataclasses.dataclass(frozen=True)
class Hardware:
    lanes: float                     # multipliers available per cycle (iso-DSP budget)
    nl_ports: int = 3                # sigmoid/tanh lookups per cycle (the GRU kernel's r, z, n tables)
    clock_mhz: float = 250.0
    fps: float = 30.0
    depth: int = 25                  # pipeline latency of one neuron-step, cycles
    state_bits: int = 16             # W of state_t
    weight_bits: int = 16
    port_bits: int = 72              # URAM / BRAM36 port width
    block_bits: int = URAM_BITS      # state memory block
    bram36: int = 144                # K26 totals
    uram: int = 64
    bram36_used: int = 18            # kernel's other memory (36 BRAM18 in the H = 32 baseline)
    state_fraction: float = 0.8      # share of the free memory hidden state may use
    weight_bw_bits: float | None = None

    @classmethod
    def calibrated(cls, gru_hidden, **kw):
        """Lane count that gives the GRU one gate row per cycle (II = H), like the current kernel."""
        return cls(lanes=costs("gru", gru_hidden).macs / gru_hidden, **kw)

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)

    @property
    def cycles_per_frame(self):
        return int(self.clock_mhz * 1e6 // self.fps)


def neuron_step_bounds(cell, H, hw, n_neurons):
    """S2: lower bounds on cycles per neuron-step."""
    c = costs(cell, H)
    state_bits = c.state_words * hw.state_bits
    banks = max(1, math.ceil(n_neurons * state_bits / hw.block_bits))
    b = {
        "compute": c.macs / hw.lanes,
        "nonlinear": c.nonlin / hw.nl_ports,
        "state_port": state_bits / (banks * hw.port_bits),
    }
    if hw.weight_bw_bits:
        b["weight_port"] = c.stored_weights * hw.weight_bits / hw.weight_bw_bits
    return b


def initiation_interval(cell, H, hw, n_neurons):
    return math.ceil(max(neuron_step_bounds(cell, H, hw, n_neurons).values()) - 1e-9)


def frame_cycles(cell, H, hw, n_neurons, interleaved=True):
    ii = initiation_interval(cell, H, hw, n_neurons)
    return n_neurons * ii + hw.depth if interleaved else n_neurons * (ii + hw.depth)


def speedup(cell, H, gru_hidden, hw, n_neurons, interleaved=True):
    """T_GRU / T_cell for one frame of n_neurons, both on the same hardware budget."""
    return frame_cycles("gru", gru_hidden, hw, n_neurons, interleaved) / frame_cycles(cell, H, hw, n_neurons, interleaved)


def max_neurons(cell, H, hw):
    """Most neurons at hw.fps: the smaller of the state-memory and frame-time limits (interleaved)."""
    free_bits = (hw.bram36 - hw.bram36_used) * BRAM36_BITS + hw.uram * URAM_BITS
    n_mem = int(hw.state_fraction * free_bits // (costs(cell, H).state_words * hw.state_bits))
    n_time = (hw.cycles_per_frame - hw.depth) // initiation_interval(cell, H, hw, n_mem)
    return min(n_mem, n_time)


def table(hidden, gru_hidden, cell_hidden, hw, n_neurons):
    """One row per (cell, H).

    Equal-H rows (every H in `hidden`) compare each cell with the GRU at the same H;
    accuracy-matched rows (`cell_hidden`, S5) compare with the GRU at `gru_hidden`, the accuracy knee.
    """
    jobs = [(c, h, False) for c in SCREEN_CELLS for h in hidden]
    jobs += [(c, h, True) for c, h in cell_hidden.items()]
    rows = []
    for cell, H, matched in jobs:
        ref_h = gru_hidden if matched else H
        c = costs(cell, H)
        b = neuron_step_bounds(cell, H, hw, n_neurons)
        rows.append({
            "cell": cell, "H": H, "accuracy_matched": matched,
            "mat_macs": c.mat_macs, "vec_macs": c.vec_macs, "nonlin": c.nonlin,
            "state_bits": c.state_words * hw.state_bits, "weights": c.n_weights, "stored_weights": c.stored_weights,
            **{f"bound_{k}": round(v, 3) for k, v in b.items()},
            "binding": max(b, key=b.get),
            "ii": initiation_interval(cell, H, hw, n_neurons),
            "frame_cycles": frame_cycles(cell, H, hw, n_neurons),
            "frame_cycles_sequential": frame_cycles(cell, H, hw, n_neurons, interleaved=False),
            "gru_hidden": ref_h,
            "speedup": round(speedup(cell, H, ref_h, hw, n_neurons), 3),
            "speedup_sequential": round(speedup(cell, H, ref_h, hw, n_neurons, interleaved=False), 3),
            "max_neurons": max_neurons(cell, H, hw),
        })
    return rows


def parse_cell_hidden(items):
    out = {}
    for item in items:
        cell, h = item.split("=")
        if cell not in SCREEN_CELLS:
            raise SystemExit(f"unknown cell {cell!r} in --cell-hidden")
        out[cell] = int(h)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden", type=int, nargs="+", default=[8, 16, 32, 64], help="equal-H rows")
    p.add_argument("--gru-hidden", type=int, default=32, help="H of the reference GRU (the accuracy knee)")
    p.add_argument("--cell-hidden", nargs="*", default=[], metavar="CELL=H",
                   help="smallest H that passes the accuracy guardrail, per cell (S5)")
    p.add_argument("--neurons", type=int, default=1024)
    p.add_argument("--lanes", type=float, help="multiplier lanes (default: GRU at --gru-hidden runs II = H)")
    p.add_argument("--nl-ports", type=int, default=3)
    p.add_argument("--depth", type=int, default=25)
    p.add_argument("--state-bits", type=int, default=16)
    p.add_argument("--clock-mhz", type=float, default=250.0)
    p.add_argument("--weight-bw-bits", type=float)
    p.add_argument("--out", default="runs/screen/cost_model.csv")
    a = p.parse_args(argv)

    kw = dict(nl_ports=a.nl_ports, depth=a.depth, state_bits=a.state_bits,
              clock_mhz=a.clock_mhz, weight_bw_bits=a.weight_bw_bits)
    hw = Hardware(lanes=a.lanes, **kw) if a.lanes else Hardware.calibrated(a.gru_hidden, **kw)
    rows = table(a.hidden, a.gru_hidden, parse_cell_hidden(a.cell_hidden), hw, a.neurons)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"lanes {hw.lanes:g} (GRU H = {a.gru_hidden} at one row per cycle), LUT ports {hw.nl_ports}, "
          f"depth {hw.depth}, N = {a.neurons}; speed-up vs the GRU at the same H, or at H = {a.gru_hidden} "
          f"for accuracy-matched rows")
    print(f"{'cell':7s} {'H':>3s} {'match':>5s} {'MACs':>6s} {'II':>4s} {'binding':>11s} "
          f"{'speedup':>8s} {'seq':>6s} {'max N':>8s}")
    for r in sorted(rows, key=lambda r: -r["speedup"]):
        print(f"{r['cell']:7s} {r['H']:3d} {'yes' if r['accuracy_matched'] else '':>5s} "
              f"{r['mat_macs'] + r['vec_macs']:6d} {r['ii']:4d} {r['binding']:>11s} "
              f"{r['speedup']:8.2f} {r['speedup_sequential']:6.2f} {r['max_neurons']:8d}")
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
