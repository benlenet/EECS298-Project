"""Headline Y measured on the board: the test split streamed through the FPGA kernel.

ref/final_test.py evaluated the deployed model (bank 0) on the test split with the bit-exact integer model
[fixed-sim]. This script repeats exactly that evaluation with the kernel on the KV260 producing the outputs [board]:

  export  run ml/eval.evaluate with a module that records every batch it is given (inputs quantized to the kernel's
          int16 format, frame-major) and answers with the integer model. Writes the batches to <work>/test_in.bin and
          the integer model's outputs to <work>/test_ref.bin (outside the repository: derived from the dataset).
  board   (on the KV260) sagru_host stream <base> golden <tag> test_in.bin test_out.bin   (run by --run-board)
  score   run the same evaluation with a module that replays the board's outputs batch by batch, in the same order;
          checks every board output against the integer model (must be bit-exact) and writes results/board_test.json.

The test split is used only for this final number (nothing is tuned). Batches are padded to their longest recording,
as in ml/metrics.predict; padded frames are run but not scored, exactly as in the [fixed-sim] evaluation.

usage: python ref/board_test.py export | run-board | score   (KRIA_PW needed for run-board)
"""
import json
import os
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "sw", "board"))
from datasets import load  # noqa: E402
from eval import evaluate  # noqa: E402
from final_test import deployed  # noqa: E402

WORK = os.environ.get("SAGRU_BOARD_TEST_WORK", r"C:\Users\areeb\sagru-work\board_test")
REMOTE = "/home/ubuntu/sagru/test"
HOST = "/home/ubuntu/sagru/host"
TAG = "h16d8relu_w12h12"


def write_batches(path, batches):
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(batches)))
        for a in batches:                               # a: (B, T) -> stored frame-major [T][B]
            B, T = a.shape
            f.write(struct.pack("<ii", B, T))
            f.write(np.ascontiguousarray(a.T).tobytes())


def read_batches(path, dtype):
    out = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<i", f.read(4))
        for _ in range(n):
            B, T = struct.unpack("<ii", f.read(8))
            out.append(np.frombuffer(f.read(2 * B * T), dtype=dtype).reshape(T, B).T.copy())
    return out


class Recorder(torch.nn.Module):
    """Integer model; records the quantized input and the raw output of every call."""

    def __init__(self, fx):
        super().__init__()
        self.fx, self.x, self.y = fx, [], []

    def forward(self, x):
        xf = x.detach().cpu().numpy().astype(np.float64)
        xr = self.fx.quantize_input(xf[..., None])[..., 0]
        y = self.fx.run(xf)
        self.x.append(np.asarray(xr, np.int64).astype(np.int16))
        self.y.append(np.asarray(y, np.int64).astype(np.uint16))
        return torch.from_numpy(np.asarray(self.fx.out_float(y), np.float32))


class Replay(torch.nn.Module):
    """Answers each call with the next batch of board outputs (same order as the recording)."""

    def __init__(self, fx, ys, shapes):
        super().__init__()
        self.fx, self.ys, self.shapes, self.k = fx, ys, shapes, 0

    def forward(self, x):
        y = self.ys[self.k]
        assert tuple(x.shape) == self.shapes[self.k] == y.shape, "call %d: shape differs from the recording" % self.k
        self.k += 1
        return torch.from_numpy(np.asarray(self.fx.out_float(y.astype(np.int64)), np.float32))


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    os.makedirs(WORK, exist_ok=True)
    fin, fref, fout = (os.path.join(WORK, n) for n in ("test_in.bin", "test_ref.bin", "test_out.bin"))
    if step == "export":
        store = load(("test",), device="cpu")
        _, fxm, arch = deployed()
        rec = Recorder(fxm.fx)
        with torch.no_grad():
            e = evaluate(rec, store, arch.get("kind", "gauss"), arch.get("delay", 8))
        write_batches(fin, rec.x)
        write_batches(fref, rec.y)
        n = sum(a.size for a in rec.x)
        print("export: %d batches, %d neuron-steps; fixed-sim score %.4f native %.4f" % (len(rec.x), n, e["score"],
                                                                                       e["native"]["median_r"]))
    elif step == "run-board":
        import remote
        cli = remote.connect()
        try:
            remote.run(cli, "mkdir -p %s" % REMOTE, echo=False)
            remote.put(cli, fin, REMOTE + "/test_in.bin")
            rc, o, e = remote.run(cli, "cd %s && ./sagru_host stream 0xA0000000 golden %s %s/test_in.bin %s/test_out.bin"
                                  % (HOST, TAG, REMOTE, REMOTE), sudo=True, timeout=3600, echo=False)
            print(o, e)
            if rc != 0:
                raise SystemExit("board run failed (rc %d)" % rc)
            remote.get(cli, REMOTE + "/test_out.bin", fout)
            info = remote.run(cli, "uname -r; grep ' pl0_ref ' /sys/kernel/debug/clk/clk_summary; md5sum "
                                   "/lib/firmware/xilinx/sagru/sagru.bit.bin", sudo=True, echo=False)[1]
        finally:
            cli.close()
        with open(os.path.join(WORK, "board_run.txt"), "w") as f:
            f.write(o + "\n" + info)
        print(info)
    elif step == "score":
        t0 = time.time()
        xs, refs, outs = read_batches(fin, np.int16), read_batches(fref, np.uint16), read_batches(fout, np.uint16)
        assert len(xs) == len(refs) == len(outs)
        mism = sum(int((r != o).sum()) for r, o in zip(refs, outs))
        total = sum(r.size for r in refs)
        store = load(("test",), device="cpu")
        _, fxm, arch = deployed()
        rp = Replay(fxm.fx, outs, [x.shape for x in xs])
        with torch.no_grad():
            e = evaluate(rp, store, arch.get("kind", "gauss"), arch.get("delay", 8))
        assert rp.k == len(outs), "the evaluation used %d of %d batches" % (rp.k, len(outs))
        fixed = json.load(open(os.path.join(ROOT, "results", "final_test.json")))["deployed_fixed"]
        run = open(os.path.join(WORK, "board_run.txt")).read()
        res = dict(split="test", label="[board]", batches=len(outs), outputs=total, mismatches_vs_integer_model=mism,
                   board_run=run.strip().splitlines(), deployed_board=e,
                   same_as_fixed_sim=all(abs(e[k]["median_r"] - fixed[k]["median_r"]) < 1e-12 for k in ("native", "nu2", "nu4", "nu6", "nu8")),
                   seconds=round(time.time() - t0))
        with open(os.path.join(ROOT, "results", "board_test.json"), "w") as f:
            json.dump(res, f, indent=1)
        print("board outputs %d, mismatches against the integer model %d" % (total, mism))
        print("board: score %.4f, native %.4f, nu2 %.4f, nu4 %.4f, nu6 %.4f, nu8 %.4f; identical to [fixed-sim]: %s" % (
            e["score"], e["native"]["median_r"], e["nu2"]["median_r"], e["nu4"]["median_r"], e["nu6"]["median_r"],
            e["nu8"]["median_r"], res["same_as_fixed_sim"]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
