"""Unit test: ref/fxp.py against the real ap_fixed, compiled with g++ and AMD's open-source
headers (Xilinx/HLS_arbitrary_Precision_Types). Exits non-zero on any mismatch.

By default it compares with the stored output of the compiled harness
(golden/fxp_reference.npz); --rebuild compiles and runs the harness again.

Covers conversion from a wide type (every rounding and saturation case, including exact
ties and both saturation edges), products of two formats, accumulation, and the update
h' = n + z * (h - n).
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from fxp import Fmt, quant

WORK = Path(os.environ.get("SPIKGRU_WORK", r"C:\Users\areeb\spikgru-work"))
INC = WORK / "external" / "HLS_arbitrary_Precision_Types" / "include"
GPP = Path(os.environ.get("SPIKGRU_GPP", r"C:\AMDDesignTools\2026.2\tps\mingw\10.0.0\win64.o\nt\bin\g++.exe"))
BUILD = WORK / "build" / "test_fxp"
GOLDEN = Path(__file__).resolve().parent / "golden" / "fxp_reference.npz"

SRC_F = 24                                   # wide source: ap_fixed<56,32>
DST = [Fmt(16, 6), Fmt(12, 3), Fmt(10, 2), Fmt(8, 2), Fmt(8, 4), Fmt(14, 4), Fmt(18, 6),
       Fmt(16, 2), Fmt(12, 1, False), Fmt(10, 1, False), Fmt(16, 8, False)]
WF, HF, GF = Fmt(12, 3), Fmt(16, 2), Fmt(12, 1, False)


def cpp():
    L = ["#include <ap_fixed.h>", "#include <cstdio>", "#include <cstdlib>",
         "typedef ap_fixed<56,32> wide_t;",
         "typedef %s w_t; typedef %s h_t; typedef %s g_t;" % (WF.cpp(), HF.cpp(), GF.cpp()),
         "template<class T> long long raw(T x){ long long r = x.range().to_int64(); return r; }",
         "int main(int argc, char** argv){",
         " FILE* f = fopen(argv[1], \"r\"); FILE* o = fopen(argv[2], \"w\"); long long n;",
         " if (fscanf(f, \"%lld\", &n) != 1) return 2;",
         " for (long long i = 0; i < n; i++) { long long v; if (fscanf(f, \"%lld\", &v) != 1) return 3;",
         "  wide_t x; x.range() = ap_int<56>(v);"]
    for k, d in enumerate(DST):
        ext = "ap_int<%d>" % d.W if d.signed else "ap_uint<%d>" % d.W
        L.append("  { %s y = x; %s r; r = y.range(); fprintf(o, \"%%lld \", (long long)r.to_int64()); }" % (d.cpp(), ext))
    L += ["  fprintf(o, \"\\n\"); }",
          " if (fscanf(f, \"%lld\", &n) != 1) return 4;",
          " for (long long i = 0; i < n; i++) { long long a[8], b[8], zr, nr;",
          "  ap_fixed<48,16> acc = 0;",
          "  h_t hv[8];",
          "  for (int j = 0; j < 8; j++) { if (fscanf(f, \"%lld %lld\", &a[j], &b[j]) != 2) return 5;",
          "   w_t w; w.range() = ap_int<%d>(a[j]); h_t h; h.range() = ap_int<%d>(b[j]); hv[j] = h; acc += w * h; }" % (WF.W, HF.W),
          "  if (fscanf(f, \"%lld %lld\", &zr, &nr) != 2) return 6;",
          "  g_t z; z.range() = ap_uint<%d>(zr); h_t nn; nn.range() = ap_int<%d>(nr);" % (GF.W, HF.W),
          "  %s p = acc; ap_int<14> pr = p.range();" % Fmt(14, 4).cpp(),
          "  h_t hn = nn + z * (hv[0] - nn); ap_int<%d> hr = hn.range();" % HF.W,
          "  fprintf(o, \"%lld %lld\\n\", (long long)pr.to_int64(), (long long)hr.to_int64()); }",
          " fclose(o); return 0; }"]
    return "\n".join(L) + "\n"


def vectors():
    """Deterministic test vectors (seeded), so the stored reference output stays valid."""
    rng = np.random.default_rng(1)
    v = [rng.integers(-(1 << b), 1 << b, 4000) for b in (8, 16, 22, 26, 30, 34, 40)]
    for d in DST:                                   # exact ties, neighbours, saturation edges
        sh = SRC_F - d.f
        k = rng.integers(-40, 40, 400)
        tie = (k << sh) + (1 << (sh - 1))
        v += [tie, tie - 1, tie + 1]
        for edge in (d.lo, d.hi):
            e = np.int64(edge) << sh
            v.append(np.array([e - 1, e, e + 1, e + (1 << (sh - 1)) - 1, e + (1 << (sh - 1)), e - (1 << (sh - 1))]))
    v = np.concatenate(v).astype(np.int64)
    n2 = 6000
    a = rng.integers(WF.lo, WF.hi + 1, (n2, 8))
    b = rng.integers(HF.lo, HF.hi + 1, (n2, 8))
    z = rng.integers(0, (1 << GF.f) + 1, n2)        # 0 .. exactly 1.0
    nn = rng.integers(-(1 << HF.f), (1 << HF.f) + 1, n2)
    return v, a, b, z, nn


def digest(vec):
    return hashlib.sha256(b"".join(np.ascontiguousarray(q).astype("<i8").tobytes() for q in vec)).hexdigest()


def parse(path, n1):
    lines = Path(path).read_text().splitlines()
    return (np.array([list(map(int, s.split())) for s in lines[:n1]], dtype=np.int64),
            np.array([list(map(int, s.split())) for s in lines[n1:]], dtype=np.int64))


def rebuild(vec):
    """Compile and run the ap_fixed harness (needs permission to run locally built programs)."""
    v, a, b, z, nn = vec
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "t.cpp").write_text(cpp())
    env = dict(os.environ, PATH=str(GPP.parent) + os.pathsep + os.environ["PATH"])
    subprocess.run([str(GPP), "-O1", "-std=c++14", "-w", "-I", str(INC), "t.cpp", "-o", "t.exe"], cwd=BUILD, env=env, check=True)
    with open(BUILD / "in.txt", "w") as f:
        f.write("%d\n" % len(v) + "\n".join(map(str, v)) + "\n%d\n" % len(z))
        for i in range(len(z)):
            f.write(" ".join("%d %d" % (a[i, j], b[i, j]) for j in range(8)) + " %d %d\n" % (z[i], nn[i]))
    subprocess.run([str(BUILD / "t.exe"), "in.txt", "out.txt"], cwd=BUILD, env=env, check=True)
    store(vec, BUILD / "out.txt")


def store(vec, out_txt):
    g1, g2 = parse(out_txt, len(vec[0]))
    assert g1.shape == (len(vec[0]), len(DST)) and g2.shape == (len(vec[3]), 2), "incomplete harness output"
    GOLDEN.parent.mkdir(exist_ok=True)
    np.savez_compressed(GOLDEN, conv=g1, ops=g2, digest=digest(vec), formats=[d.cpp() for d in DST])


def main(q=quant):
    vec = vectors()
    v, a, b, z, nn = vec
    if "--rebuild" in sys.argv:
        rebuild(vec)
    g = np.load(GOLDEN)
    assert str(g["digest"]) == digest(vec), "stored reference does not match these vectors; run --rebuild"
    assert list(g["formats"]) == [d.cpp() for d in DST]
    bad = 0
    for k, d in enumerate(DST):
        m = int((q(v, SRC_F, d) != g["conv"][:, k]).sum())
        bad += m
        print("%-40s %6d values  mismatches %d" % (d.cpp(), len(v), m))
    p = q((a * b).sum(1), WF.f + HF.f, Fmt(14, 4))
    hn = q((nn << GF.f) + z * (b[:, 0] - nn), HF.f + GF.f, HF)
    m1, m2 = int((p != g["ops"][:, 0]).sum()), int((hn != g["ops"][:, 1]).sum())
    print("accumulate + quantize: mismatches %d of %d;  state update: %d of %d" % (m1, len(z), m2, len(z)))
    bad += m1 + m2
    print("RESULT", "PASS" if bad == 0 else "FAIL")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
