"""Turn the placement dump of extract_placement.tcl into the small JSON the fabric figure is drawn from.

    python report/figures/extract_placement.py <dump_dir> [out.json]

Geometry is in CLB rows (0 at the bottom, 240 rows on the XCK26) and in columns ordered left to right as on the
device. A DSP48E2 site is 2.5 rows high, a block-RAM tile 5, a URAM288 site 3.75; these follow from the site counts
per column (96, 48 and 64 over 240 rows). Every placed cell is put in one of four classes by its instance name:
    0 lane 0, 1 lane 1   frame loop, state memory, bank map and weight memories of that lane
    2 links              reader, splitter, merger, writer and the FIFOs between them
    3 bus and control    AXI ports, register block, bank loading, map commands, SmartConnects, reset
A slice takes the class most of its cells belong to.
"""
import collections
import csv
import json
import os
import re
import sys

LANE = re.compile(r"/(?:lane_frame_|h_mem_l_|bank_map_l_|p_ZL\d+(?:Wh|Wi|BHN|BO|WO|B)_l_)([01])(?:_|$)")
LINKS = re.compile(r"/grp_lanes_frame_fu_\d+/")


def cls(name):
    m = LANE.search(name)
    if m:
        return int(m.group(1))
    return 2 if LINKS.search(name) else 3


def main():
    d = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "lanes_placement.json")
    site = {}
    for n, t, x, y, u in csv.reader(open(os.path.join(d, "sites.csv"))):
        site[n] = (t, int(x))
    # columns, left to right
    kind_of = lambda t: "clb" if t.startswith("SLICE") else "dsp" if t.startswith("DSP") else "uram" if t.startswith("URAM") else "bram" if t.startswith("RAMB") else None
    colx = {}
    for n, (t, x) in site.items():
        k = kind_of(t)
        if k:
            colx.setdefault((k, int(re.search(r"_X(\d+)Y", n).group(1))), x)
    cols = sorted(colx.items(), key=lambda kv: kv[1])
    col_index = {key: i for i, (key, x) in enumerate(cols)}

    votes = collections.defaultdict(collections.Counter)          # site -> class counts
    hard = {}                                                     # hard-block site -> class
    counts = collections.Counter()
    for line in open(os.path.join(d, "cells.csv")):
        loc, ref, name = line.rstrip("\n").split(",", 2)
        c = cls(name)
        if loc.startswith("SLICE"):
            votes[loc][c] += 1
        elif loc.startswith(("DSP48E2", "URAM288", "RAMB")):
            hard[loc] = c
            counts["%s_%d" % (loc.split("_")[0].lower(), c)] += 1
    xy = lambda n: tuple(int(v) for v in re.search(r"_X(\d+)Y(\d+)", n).groups())

    slices = collections.defaultdict(dict)                        # column index -> {row: class}
    for loc, v in votes.items():
        x, y = xy(loc)
        c = v.most_common(1)[0][0]
        slices[col_index[("clb", x)]][y] = c
        counts["slice_%d" % c] += 1
    runs = []                                                     # [column, row0, row1 (exclusive), class]
    for ci in sorted(slices):
        rows = slices[ci]
        y = 0
        while y < 240:
            if y in rows:
                y1 = y
                while y1 + 1 in rows and rows[y1 + 1] == rows[y]:
                    y1 += 1
                runs.append([ci, y, y1 + 1, rows[y]])
                y = y1 + 1
            else:
                y += 1

    dsp, uram, bram = [], [], []
    for n, (t, x) in site.items():
        k = kind_of(t)
        if k == "dsp":
            sx, sy = xy(n)
            dsp.append([col_index[("dsp", sx)], sy, hard.get(n, -1)])
        elif k == "uram":
            sx, sy = xy(n)
            uram.append([col_index[("uram", sx)], sy, hard.get(n, -1)])
    tiles = {}                                                    # block RAM: one tile of 5 rows = one RAMB36 or two RAMB18
    for n, (t, x) in site.items():
        if kind_of(t) == "bram":
            sx, sy = xy(n)
            ty = sy if n.startswith("RAMB36") else sy // 2
            key = (col_index[("bram", sx)], ty)
            tiles.setdefault(key, -1)
            if n in hard:
                tiles[key] = hard[n]
    bram = [[c, y, v] for (c, y), v in sorted(tiles.items())]

    # cascade chains: runs of DSP sites linked PCOUT -> PCIN
    nxt = {}
    for load, drv in csv.reader(open(os.path.join(d, "cascade.csv"))):
        nxt[drv] = load
    heads = [s for s in nxt if s not in set(nxt.values())]
    chains, lengths = [], collections.Counter()
    for h in heads:
        seq = [h]
        while seq[-1] in nxt:
            seq.append(nxt[seq[-1]])
        xs = {xy(s)[0] for s in seq}
        ys = sorted(xy(s)[1] for s in seq)
        lengths[len(seq)] += 1
        if len(xs) == 1 and ys == list(range(ys[0], ys[0] + len(seq))):
            chains.append([col_index[("dsp", xs.pop())], ys[0], ys[-1] + 1, hard.get(h, -1)])
        else:
            counts["chains_not_contiguous"] += 1

    pblocks = []
    for line in open(os.path.join(d, "pblocks.txt")):
        name, rng = line.strip().split(";")
        m = re.match(r"CLOCKREGION_X\d+Y(\d+):CLOCKREGION_X\d+Y(\d+)", rng)
        pblocks.append([name, int(m.group(1)) * 60, (int(m.group(2)) + 1) * 60])

    data = dict(cols=[k for (k, i), x in cols], rows=240, slice_runs=runs, dsp=sorted(dsp), uram=sorted(uram), bram=bram,
                chains=sorted(chains), chain_lengths={str(k): v for k, v in sorted(lengths.items())}, cascaded=len(nxt),
                pblocks=pblocks, counts=dict(sorted(counts.items())))
    json.dump(data, open(out, "w"), separators=(",", ":"))
    print("columns", len(cols), "slice runs", len(runs), "chains", len(chains), dict(lengths))
    print(dict(sorted(counts.items())))
    print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
