"""hls/src/gru_kernel.cpp: C simulation against the bit-exact reference (hls/tb/gru_tb.cpp).

Needs g++ and the Vitis HLS headers; skipped otherwise.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from quant.accuracy import find_include
from quant.export_hls import main as export_main

REPO = Path(__file__).resolve().parent.parent


def test_interleaved_kernel_matches_the_reference_bit_for_bit(tmp_path):
    if not shutil.which("g++"):
        pytest.skip("g++ not found")
    try:
        include = find_include()
    except SystemExit:
        pytest.skip("Vitis HLS headers not found")
    # H = 5 is not a power of two, and filling every state slot (neurons = n-max)
    # checks the last neuron's rows and TLAST at the memory's edge.
    export_main(["--random-hidden", "5", "--n-max", "3", "--neurons", "3", "--frames", "40", "--out", str(tmp_path)])
    exe = tmp_path / "gru_csim.exe"
    subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-I", include, "-I", str(REPO / "hls/include"),
                    "-I", str(tmp_path), "-I", str(REPO / "hls/src"), str(REPO / "hls/tb/gru_tb.cpp"),
                    str(REPO / "hls/src/gru_kernel.cpp"), "-o", str(exe)], check=True)
    run = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 0 and "kernel vs reference: 0 mismatches" in run.stdout, run.stdout
