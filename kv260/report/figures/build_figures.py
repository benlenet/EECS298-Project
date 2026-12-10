"""Figures for the design report: the algorithm (6) and the hardware pipeline (10).

    python report/figures/build_figures.py

writes, next to this file:
    <name>.svg      one standalone figure each (light theme, fonts fall back to the system sans)
    visuals.html    all figures on one page (theme-aware; the body of a published page, so it has no <html> wrapper)
    README.md       the list of figures with captions and sources

Every number is copied from the design report or from the result files named in the captions; nothing is
measured here. The example trace comes from extract_example.py (a validation recording, never the test split).
"""
import html
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------------------------------------
# tokens (light, dark). The three series colors are the validated slots 1-3 of the chart palette.
TOK = {
    "plane": ("#f2f4f7", "#0d1014"), "surface": ("#fdfdfe", "#161a20"), "ink": ("#10151c", "#eef1f4"),
    "ink2": ("#4a5360", "#b9c1cb"), "muted": ("#76808d", "#8a94a0"), "grid": ("#e3e7ec", "#262c34"),
    "axis": ("#c2c9d2", "#3a424d"), "box": ("#eef2f6", "#1d232b"), "boxs": ("#b4bec9", "#48525e"),
    "lane": ("#f6f8fa", "#12161b"), "s1": ("#2a78d6", "#3987e5"), "s2": ("#eb6834", "#d95926"),
    "s3": ("#1baf7a", "#199e70"), "hl": ("#e4eefb", "#152841"), "hl2": ("#fdeee6", "#3a2015"),
    "hl3": ("#e2f5ee", "#12302a"), "neutral": ("#9aa4b0", "#6c7783"),
}
FONT = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif'
MONO = '"IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace'

# The presentation deck's dark style (colours sampled from the deck's slide): one token set, no light / dark pair.
# s1 is the deck's periwinkle accent taken one step darker so that it passes the palette checks on this surface
# (validate_palette.js "#7f89f0,#d95926,#199e70" --mode dark --surface "#161920" --pairs all: all checks pass).
DECK = {
    "plane": "#161920", "surface": "#161920", "ink": "#f5f4f0", "ink2": "#b9bbc1", "muted": "#8d9097", "grid": "#2c2f38",
    "axis": "#474a4e", "box": "#20242d", "boxs": "#4d5260", "lane": "#1b1e26", "s1": "#7f89f0", "s2": "#d95926",
    "s3": "#199e70", "hl": "#323754", "hl2": "#3b2318", "hl3": "#12302a", "neutral": "#6c7783",
}
DECK_FONT = '"Space Grotesk", "Segoe UI", system-ui, sans-serif'
DECK_MONO = '"Space Mono", Consolas, monospace'

# class rules shared by the page (with var()) and the standalone files (values substituted)
SVG_CSS = """
.fg text{font-family:%(font)s;font-size:12.5px;fill:var(--ink)}
.fg .t2{fill:var(--ink2)}
.fg .tm{fill:var(--muted);font-size:11.5px}
.fg .tb{font-weight:600}
.fg .tn{font-variant-numeric:tabular-nums}
.fg .mono{font-family:%(mono)s;font-size:11.5px;fill:var(--ink2)}
.fg .tw{fill:#ffffff;font-weight:600;font-size:12px}
.fg .lbl{paint-order:stroke;stroke:var(--surface);stroke-width:5px;stroke-linejoin:round}
.fg .box{fill:var(--box);stroke:var(--boxs);stroke-width:1}
.fg .boxhl{fill:var(--hl);stroke:var(--s1);stroke-width:1.25}
.fg .boxo{fill:var(--hl2);stroke:var(--s2);stroke-width:1.25}
.fg .boxa{fill:var(--hl3);stroke:var(--s3);stroke-width:1.25}
.fg .lane{fill:var(--lane);stroke:var(--grid);stroke-width:1}
.fg .cell{fill:var(--s1)}
.fg .cell0{fill:none;stroke:var(--boxs);stroke-width:1}
.fg .cellb{fill:var(--neutral)}
.fg .ln{fill:none;stroke:var(--ink2);stroke-width:1.25;stroke-linejoin:round;stroke-linecap:round}
.fg .lnthin{fill:none;stroke:var(--muted);stroke-width:1}
.fg .ah{fill:var(--ink2)}
.fg .grid{stroke:var(--grid);stroke-width:1;fill:none}
.fg .axis{stroke:var(--axis);stroke-width:1;fill:none}
.fg .in{fill:none;stroke:var(--ink2);stroke-width:1.5;stroke-linejoin:round}
.fg .gt{fill:none;stroke:var(--neutral);stroke-width:1.5;stroke-linejoin:round}
.fg .gtw{fill:var(--neutral);opacity:.22;stroke:none}
.fg .spk{stroke:var(--ink);stroke-width:1.5}
.fg .l1{fill:none;stroke:var(--s1);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.fg .l2{fill:none;stroke:var(--s2);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.fg .l3{fill:none;stroke:var(--s3);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.fg .ln0{fill:none;stroke:var(--neutral);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.fg .w1{fill:var(--s1);opacity:.12;stroke:none}
.fg .f1{fill:var(--s1)}
.fg .f2{fill:var(--s2)}
.fg .f3{fill:var(--s3)}
.fg .fn{fill:var(--neutral)}
.fg .ring{stroke:var(--surface);stroke-width:2}
.fg .bud{stroke:var(--ink);stroke-width:1.25;fill:none}
.fg .dim{stroke:var(--ink);stroke-width:1;fill:none}
.fg .idle{fill:none;stroke:var(--axis);stroke-width:1}
.fg .fab{fill:var(--lane);stroke:var(--boxs);stroke-width:1}
.fg .s1t{fill:var(--s1);opacity:.34}
.fg .s2t{fill:var(--s2);opacity:.36}
.fg .site0{fill:none;stroke:var(--axis);stroke-width:.6}
.fg .chain{fill:none;stroke:var(--ink);stroke-width:1}
.fg .dash{fill:none;stroke:var(--ink2);stroke-width:1;stroke-dasharray:4 3}
.fg .zoom{fill:none;stroke:var(--ink);stroke-width:1.25}
.fg .zl{fill:none;stroke:var(--muted);stroke-width:.8}
.fg .l1t{fill:none;stroke:var(--s1);stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round}
.fg .l2t{fill:none;stroke:var(--s2);stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round}
.fg .ah1{fill:var(--s1)}
.fg .ah2{fill:var(--s2)}
.fg .big{font-size:21px;font-weight:600;font-variant-numeric:tabular-nums}
.fg .hd{font-size:14px;font-weight:600}
.fg .fifo{fill:var(--surface);stroke:var(--s3);stroke-width:1.25}
""" % dict(font=FONT, mono=MONO)


def esc(s):
    return html.escape(str(s), quote=True)


def n0(v):
    return "{:,}".format(int(round(v)))


def tw(s, size=12.5):
    """Rough text width in px (Plex Sans averages a little over half an em per character)."""
    return len(s) * size * 0.56


class Fig:
    def __init__(self, name, W, H, label):
        self.name, self.W, self.H, self.label = name, W, H, label
        self.el = []

    def add(self, s):
        self.el.append(s)

    def rect(self, x, y, w, h, cls="box", rx=6, tip=None):
        t = ' data-tip="%s"' % esc(tip) if tip else ""
        self.add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="%g" class="%s"%s/>' % (x, y, w, h, rx, cls, t))

    def text(self, x, y, s, cls="", anchor=None, rot=None):
        a = ' text-anchor="%s"' % anchor if anchor else ""
        r = ' transform="rotate(%g %.1f %.1f)"' % (rot, x, y) if rot else ""
        c = ' class="%s"' % cls if cls else ""
        self.add('<text x="%.1f" y="%.1f"%s%s%s>%s</text>' % (x, y, c, a, r, esc(s)))

    def boxtext(self, x, y, w, h, rows, cls="box", lh=16, rx=6, sub="t2"):
        """A box with centered lines; the first line is bold."""
        self.rect(x, y, w, h, cls, rx)
        y0 = y + h / 2 - len(rows) * lh / 2 + lh * 0.72
        for i, r in enumerate(rows):
            c = "tb" if i == 0 else sub
            self.text(x + w / 2, y0 + i * lh, r, c, "middle")

    def path(self, pts, cls="ln", arrow=False, close=False):
        d = "M" + " L".join("%.1f,%.1f" % p for p in pts) + (" Z" if close else "")
        m = ' marker-end="url(#%s-ah)"' % self.name if arrow else ""
        self.add('<path d="%s" class="%s"%s/>' % (d, cls, m))

    def arrow(self, *pts, cls="ln"):
        self.path(list(pts), cls, arrow=True)

    def dot(self, x, y, r=4.5, cls="f1", ring=True, tip=None):
        t = ' data-tip="%s"' % esc(tip) if tip else ""
        self.add('<circle cx="%.1f" cy="%.1f" r="%g" class="%s%s"%s/>' % (x, y, r, cls, " ring" if ring else "", t))

    def hline(self, x0, x1, y, cls="grid"):
        self.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" class="%s"/>' % (x0, y, x1, y, cls))

    def vline(self, x, y0, y1, cls="grid"):
        self.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" class="%s"/>' % (x, y0, x, y1, cls))

    def bar(self, x, y, w, h, cls, tip=None, r=4):
        """Horizontal bar growing from x: square at the baseline, rounded at the data end."""
        r = min(r, w / 2)
        d = "M%.1f,%.1f h%.1f a%g,%g 0 0 1 %g,%g v%.1f a%g,%g 0 0 1 %g,%g h%.1f Z" % (
            x, y, w - r, r, r, r, r, h - 2 * r, r, r, -r, r, -(w - r))
        t = ' data-tip="%s"' % esc(tip) if tip else ""
        self.add('<path d="%s" class="%s"%s/>' % (d, cls, t))

    def body(self):
        defs = ('<defs><marker id="%s-ah" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="8" refX="8.5" refY="4" '
                'orient="auto"><path d="M0,0.5 L9,4 L0,7.5 Z" class="ah"/></marker></defs>') % self.name
        return defs + "\n".join(self.el)

    def inline(self):
        return ('<svg class="fg" viewBox="0 0 %d %d" role="img" aria-label="%s" style="min-width:%dpx">%s</svg>'
                % (self.W, self.H, esc(self.label), int(self.W * (0.72 if self.W > 700 else 0.6)), self.body()))

    def standalone(self, deck=False):
        """One self-contained SVG: the report's light theme, or the presentation deck's dark style."""
        tok = DECK if deck else dict((k, v[0]) for k, v in TOK.items())
        css = re.sub(r"var\(--(\w+)\)", lambda m: tok[m.group(1)], SVG_CSS)
        if deck:
            css = css.replace(FONT, DECK_FONT).replace(MONO, DECK_MONO)
            # the deck's typeface runs about 8% wider than the report's, so the text is set that much smaller
            css = re.sub(r"font-size:([0-9.]+)px", lambda m: "font-size:%.1fpx" % (float(m.group(1)) * 0.92), css)
        return ('<svg xmlns="http://www.w3.org/2000/svg" class="fg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" '
                'aria-label="%s"><style>%s</style><rect width="100%%" height="100%%" fill="%s"/>%s</svg>\n'
                % (self.W, self.H, self.W, self.H, esc(self.label), css, tok["surface"], self.body()))


def scale(lo, hi, a, b):
    return lambda v: a + (v - lo) / (hi - lo) * (b - a)


def legend(f, x, y, items, kind="line"):
    """items: (css class, text). Returns the x after the last entry."""
    for cls, s in items:
        if kind == "line":
            f.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" class="%s"/>' % (x, y - 4, x + 18, y - 4, cls))
            x += 24
        else:
            f.add('<rect x="%.1f" y="%.1f" width="11" height="11" rx="2.5" class="%s"/>' % (x, y - 10, cls))
            x += 17
        f.text(x, y, s, "t2")
        x += tw(s) + 22
    return x


# ---------------------------------------------------------------------------------------------------------
# data
EX = json.load(open(os.path.join(HERE, "example_trace.json")))
FS, DLY = EX["fs"], EX["delay_frames"]

# test split, results/final_test.json (deployed fixed point = board, bit-identical; CNN reference in float)
LEVELS = ["native", "2", "4", "6", "8"]
R_GRU = [0.8267, 0.7689, 0.6818, 0.6308, 0.5686]
IQR_GRU = [(0.799, 0.869), (0.693, 0.838), (0.546, 0.779), (0.481, 0.722), (0.399, 0.657)]
R_CNN = [0.8177, 0.7802, 0.7077, 0.6570, 0.5989]   # same CPU-drawn noise as the GRU (results/final_test_rerun_cpu.json)

# held-out median r at native noise, bank / generalist (design report section 8)
BANKS = [("GCaMP8", 117, 0.782, 0.912, "+0.135"), ("Interneurons", 74, 0.695, 0.717, "+0.021"),
         ("Spinal cord", 44, 0.412, 0.447, "+0.046")]

# medians per phase, 57,344 neurons, paced at 30 Hz (results/overnight/o0_profile.csv, o1_host.csv, o2_board_c8.csv)
PHASES = [("Start of the night", 546.7, 918.7, 781.9, 2248.2, 2300.0),
          ("New host data path", 51.7, 918.8, 73.5, 1044.6, 1067.8),
          ("+ 8-column kernel", 51.3, 460.1, 73.5, 585.5, 614.1)]

# paced power against end-to-end p99 (results/overnight/o5_clock_*.csv, o5_clkscale*.csv, o2_power_c8.csv)
FIXED_C4 = [(1.08, 3.668, "250 MHz"), (1.78, 3.510, "143"), (2.46, 3.427, "100"), (4.76, 3.358, "50"), (9.35, 3.319, "25 MHz")]
FIXED_C8 = (0.624, 3.781)
SCALED = [(1.113, 3.297, "4-column kernel"), (0.620, 3.291, "8-column kernel")]

CAPACITY = [("A53, numpy", 2500, True), ("A53, C++, one core", 4000, True), ("A53, C++, four cores", 14000, True),
            ("FPGA kernel", 57344, False)]
RESOURCES = [("LUT", 26.8), ("Flip-flops", 19.3), ("DSP", 38.5), ("Block RAM", 14.6), ("URAM", 65.6)]

# two-lane kernel as placed and routed (lanes_placement.json, written by extract_placement.py from the routed checkpoint)
LP = json.load(open(os.path.join(HERE, "lanes_placement.json")))
COLW = {"clb": 1.0, "dsp": 1.6, "bram": 1.6, "uram": 2.4}        # drawn column widths, in logic-column units
ROWS = {"dsp": 2.5, "bram": 5.0, "uram": 3.75}                    # site heights in logic rows

FIGS, CAPS = {}, {}


def done(f, title, caption, ev, src):
    FIGS[f.name] = f
    CAPS[f.name] = dict(title=title, caption=caption, ev=ev, src=src)


# ---------------------------------------------------------------------------------------------------------
# A1  example trace
def fig_example():
    f = Fig("algo_example_trace", 960, 452, "A 24 second validation recording: the fluorescence trace, the true spikes, "
            "and the model's spike rate on top of the true rate.")
    x, s, t, p = EX["x"], EX["spikes"], EX["target"], EX["pred"]
    n = len(x)
    X0, X1 = 64, 936
    sx = scale(0, n / FS, X0, X1)
    # panel 1: dF/F
    top, bot = 44, 170
    lo, hi = -0.2, 1.2
    sy = scale(lo, hi, bot, top)
    f.text(X0, 26, "Input: fluorescence ΔF/F, one sample every 33.3 ms", "tb")
    for v in (0.0, 0.5, 1.0):
        f.hline(X0, X1, sy(v), "axis" if v == 0 else "grid")
        f.text(X0 - 8, sy(v) + 4, "%.1f" % v, "tm tn", "end")
    f.path([(sx(i / FS), sy(v)) for i, v in enumerate(x)], "in")
    # panel 2: spikes
    f.text(X0, 204, "True spikes (simultaneous electrophysiology)", "tb")
    f.hline(X0, X1, 238, "axis")
    for i, c in enumerate(s):
        if c:
            f.vline(sx(i / FS), 238, 238 - 18, "spk")
    # panel 3: rate
    top, bot = 296, 404
    hi = 18.0
    sy = scale(0, hi, bot, top)
    f.text(X0, 276, "Spike rate (spikes/s)", "tb")
    xe = legend(f, X0 + 170, 276, [("gt", "true rate (spikes smoothed, σ = 50 ms)"),
                                   ("l1", "model output, shifted back by its 267 ms delay")])
    assert xe < X1 + 20, xe
    for v in (0, 6, 12, 18):
        f.hline(X0, X1, sy(v), "axis" if v == 0 else "grid")
        f.text(X0 - 8, sy(v) + 4, "%d" % v, "tm tn", "end")
    tp = [(sx(i / FS), sy(v * FS)) for i, v in enumerate(t)]
    f.path([(X0, bot)] + tp + [(X1, bot)], "gtw", close=True)
    f.path(tp, "gt")
    f.path([(sx((i - DLY) / FS), sy(v * FS)) for i, v in enumerate(p) if i >= DLY], "l1")
    for v in range(0, 25, 2):
        f.vline(sx(v), bot, bot + 5, "axis")
        f.text(sx(v), bot + 19, "%d" % v, "tm tn", "middle")
    f.text((X0 + X1) / 2, bot + 38, "time (s)", "tm", "middle")
    done(f, "The model turns a fluorescence trace into a spike rate, 267 ms behind real time",
         "A 24 s stretch of one validation neuron (dataset %s, native noise ν = %.2f, 19 spikes). The blue line is the output of "
         "the deployed 12-bit model, the same arithmetic that runs on the FPGA. Correlation with the true rate on this "
         "recording: r = %.2f; the median over the %d validation recordings is %.2f, so this is an ordinary case."
         % (EX["ds"], EX["nu"], EX["r_recording"], EX["n_val_recordings"], EX["median_r_val_recordings"]),
         ["fixed-sim"], "report/figures/example_trace.json (from extract_example.py)")


# A2  the output delay on one isolated spike
def fig_delay():
    f = Fig("algo_delay_zoom", 960, 330, "One isolated spike: the fluorescence rises after the spike, and the model answers "
            "8 frames, 267 ms, later.")
    x, s, t, p = EX["x"], EX["spikes"], EX["target"], EX["pred"]
    ts = [i for i, c in enumerate(s) for _ in range(int(c))]
    iso = [a for k, a in enumerate(ts) if (k == 0 or a - ts[k - 1] > 30) and (k == len(ts) - 1 or ts[k + 1] - a > 30)
           and 15 <= a <= len(s) - 45]
    sums = sorted(sum(p[a:a + 21]) for a in iso)
    med = (sums[(len(sums) - 1) // 2] + sums[len(sums) // 2]) / 2
    a = min(iso, key=lambda q: (abs(sum(p[q:q + 21]) - med), q))      # the most typical response; ties: the earlier spike
    lag = max(range(21), key=lambda k: p[a + k])
    A, B = a - 12, a + 40
    X0, X1 = 64, 936
    sx = scale(-12 * 1000 / FS, 40 * 1000 / FS, X0, X1)
    ms = lambda i: (i - a) * 1000.0 / FS
    # panel 1
    top, bot = 40, 118
    sy = scale(-0.05, 0.4, bot, top)
    f.text(X0, 24, "Fluorescence ΔF/F", "tb")
    for v in (0.0, 0.2, 0.4):
        f.hline(X0, X1, sy(v), "axis" if v == 0 else "grid")
        f.text(X0 - 8, sy(v) + 4, "%.1f" % v, "tm tn", "end")
    pts = [(sx(ms(i)), sy(x[i])) for i in range(A, B + 1)]
    f.path(pts, "in")
    for q in pts:
        f.add('<circle cx="%.1f" cy="%.1f" r="2" class="fn"/>' % q)
    # panel 2
    top, bot = 188, 268
    hi = 12.0
    sy = scale(0, hi, bot, top)
    f.text(X0, 172, "Spike rate (spikes/s)", "tb")
    xe = legend(f, X0 + 150, 172, [("gt", "true rate"), ("lnthin", "true rate delayed 8 frames (training target)"),
                                   ("l1", "model output as it is produced")])
    assert xe < X1 + 20, xe
    for v in (0, 6, 12):
        f.hline(X0, X1, sy(v), "axis" if v == 0 else "grid")
        f.text(X0 - 8, sy(v) + 4, "%d" % v, "tm tn", "end")
    tp = [(sx(ms(i)), sy(t[i] * FS)) for i in range(A, B + 1)]
    f.path([(tp[0][0], bot)] + tp + [(tp[-1][0], bot)], "gtw", close=True)
    f.path(tp, "gt")
    f.path([(sx(ms(i)), sy(t[i - DLY] * FS)) for i in range(A, B + 1)], "lnthin")
    pp = [(sx(ms(i)), sy(p[i] * FS)) for i in range(A, B + 1)]
    f.path(pp, "l1")
    for q in pp:
        f.add('<circle cx="%.1f" cy="%.1f" r="2.5" class="f1"/>' % q)
    # the spike and the delay
    assert max(x[A:B + 1]) < 0.4 and max(p[A:B + 1]) * FS < hi
    f.vline(sx(0), 40, 118, "spk")
    f.vline(sx(0), 188, 268, "spk")
    f.text(sx(0) - 6, 52, "spike", "tb lbl", "end")
    y = 142
    x8 = sx(DLY * 1000.0 / FS)
    f.path([(sx(0), y - 5), (sx(0), y + 5)], "dim")
    f.path([(x8, y - 5), (x8, y + 5)], "dim")
    f.path([(sx(0) + 1, y), (x8 - 1, y)], "dim", arrow=True)
    f.text(x8 + 8, y + 4, "output delay: 8 frames = 267 ms", "tb")
    for v in range(-400, 1400, 200):
        f.vline(sx(v), bot, bot + 5, "axis")
        f.text(sx(v), bot + 19, "%d" % v, "tm tn", "middle")
    f.text((X0 + X1) / 2, bot + 40, "time relative to the spike (ms); each dot is one 30 Hz frame", "tm", "middle")
    done(f, "Why the output is late: the model waits to see the fluorescence rise",
         "One isolated spike from the recording above. The calcium signal peaks several frames after the spike, so an answer at "
         "the spike's own frame would be a guess. The model is trained to report the rate of 8 frames ago; here its output "
         "peaks %d frames after the spike. Without any delay the pilot score was 0.27 against 0.69 at 8 frames; 4 frames gave 0.62."
         % lag, ["fixed-sim", "float-sim"], "report/figures/example_trace.json; design report section 2")


# A3  one GRU step
def fig_gru():
    f = Fig("algo_gru_step", 960, 400, "One model step for one neuron: the new sample and the stored state feed three gates, "
            "which produce the new state and the output rate.")
    f.boxtext(24, 40, 148, 56, ["x[t]", "new ΔF/F sample, 16 bit"], "boxo")
    f.text(24, 128, "Every gate reads the new", "t2")
    f.text(24, 144, "sample and the old state:", "t2")
    f.text(24, 160, "768 + 48 multiplies.", "t2")
    # gates
    G = [(40, "reset gate r", "σ(Wr·[x, h] + br)"), (140, "candidate n", "tanh(Wn·x + bn + r·(Whn·h + bhn))"),
         (240, "update gate z", "σ(Wz·[x, h] + bz)")]
    for y, a, b in G:
        f.rect(232, y, 288, 60, "box")
        f.text(376, y + 25, a, "tb", "middle")
        f.text(376, y + 44, b, "mono", "middle")
    # trunk: x joins the state read
    f.path([(172, 68), (204, 68)], "ln")
    f.path([(204, 336), (204, 70)], "ln")
    for y in (70, 170, 270):
        f.arrow((204, y), (232, y))
        if y != 70:
            f.add('<circle cx="204" cy="%d" r="2.5" class="ah"/>' % y)
    f.add('<circle cx="204" cy="68" r="2.5" class="ah"/>')
    f.arrow((376, 100), (376, 140))
    f.text(386, 124, "r decides how much of the past enters n", "t2 lbl")
    # blend
    f.rect(572, 140, 200, 60, "boxhl")
    f.text(672, 165, "new state h[t]", "tb", "middle")
    f.text(672, 184, "n + z·(h[t−1] − n)", "mono", "middle")
    f.arrow((520, 170), (572, 170))
    f.text(546, 162, "n", "tb lbl", "middle")
    f.arrow((520, 270), (600, 270), (600, 200))
    f.text(548, 262, "z", "tb lbl", "middle")
    f.arrow((668, 336), (668, 200))
    f.text(676, 302, "h[t−1]", "mono lbl")
    f.arrow((740, 200), (740, 336))
    f.text(748, 302, "h[t]", "mono lbl")
    # state memory
    f.rect(24, 336, 748, 44, "box")
    f.text(398, 363, "state memory: 16 values × 12 bit per neuron, read at the start of a step, rewritten at its end", "t2", "middle")
    # readout
    f.boxtext(808, 140, 136, 60, ["readout", "ReLU(w·h[t] + b)"], "box", sub="mono")
    f.arrow((772, 170), (808, 170))
    f.arrow((876, 200), (876, 256))
    f.boxtext(792, 256, 152, 64, ["y[t], 16 bit", "spike rate of 8 frames", "(267 ms) ago"], "boxhl")
    done(f, "One step of the model: three gates decide what to keep of a 16-value memory",
         "A GRU with 16 hidden units, run once per neuron per frame. The update gate z keeps the old state where nothing happened "
         "and replaces it where the trace changed; the readout turns the state into a rate. One step costs 832 weight multiplies "
         "(768 recurrent, 48 input, 16 readout) and 192 bits of state. σ and tanh come from 1,024-entry tables. A weight bank is "
         "897 words: 832 weights at 12 bits and 65 biases.", ["analytic"], "ref/fixed_gru.py; design report sections 2, 4 and 6")


# A4  accuracy against noise
def fig_noise():
    f = Fig("algo_accuracy_noise", 540, 372, "Median correlation with the true spike rate at five noise levels, for the deployed "
            "model and a non-causal reference network.")
    X0, X1, top, bot = 56, 500, 76, 296
    sy = scale(0.3, 0.9, bot, top)
    xs = [X0 + 36 + i * (X1 - X0 - 72) / 4 for i in range(5)]
    legend(f, 24, 24, [("l1", "deployed GRU, 12-bit, 267 ms look-ahead")])
    legend(f, 24, 44, [("l2", "non-causal CNN reference, 1.03 s look-ahead")])
    for k in range(7):
        v = 0.3 + 0.1 * k
        f.hline(X0, X1, sy(v), "grid")
        f.text(X0 - 8, sy(v) + 4, "%.1f" % v, "tm tn", "end")
    band = [(xs[i], sy(IQR_GRU[i][1])) for i in range(5)] + [(xs[i], sy(IQR_GRU[i][0])) for i in range(4, -1, -1)]
    f.path(band, "w1", close=True)
    f.path([(xs[i], sy(R_CNN[i])) for i in range(5)], "l2")
    f.path([(xs[i], sy(R_GRU[i])) for i in range(5)], "l1")
    for i in range(5):
        f.dot(xs[i], sy(R_CNN[i]), 4.5, "f2", tip="CNN reference, %s: %.3f" % ("native noise" if i == 0 else "ν = " + LEVELS[i], R_CNN[i]))
        f.dot(xs[i], sy(R_GRU[i]), 4.5, "f1", tip="Deployed GRU, %s: %.3f (IQR %.3f to %.3f)"
              % ("native noise" if i == 0 else "ν = " + LEVELS[i], R_GRU[i], IQR_GRU[i][0], IQR_GRU[i][1]))
        f.text(xs[i], bot + 20, LEVELS[i], "tm tn", "middle")
    f.text(xs[0] - 10, sy(R_GRU[0]) - 10, "0.83", "tb tn lbl", "end")
    f.text(xs[4] + 10, sy(R_CNN[4]) - 2, "0.60", "t2 tn")
    f.text(xs[4] + 10, sy(R_GRU[4]) + 12, "0.57", "tb tn")
    f.text((X0 + X1) / 2, bot + 42, "added noise level ν (native: as recorded)", "tm", "middle")
    f.text(X0, top - 12, "median r over 28 cell groups; band: middle half of the groups", "tm")
    done(f, "Accuracy falls with noise, and the small causal model stays close to the large reference",
         "Test split, run once after every choice was fixed. The deployed model's numbers were streamed through the FPGA "
         "(22.4 million outputs, all identical to the fixed-point model). The CNN sees four times further ahead and keeps "
         "0.03 more at the highest noise (same noise draws for both).", ["board", "float-sim"], "results/board_test.json, results/final_test_rerun_cpu.json")


# A5  specialist banks
def fig_banks():
    f = Fig("algo_bank_gain", 540, 372, "Median correlation on held-out recordings with the generalist weights and with the "
            "specialist weight bank, for three groups of cells.")
    X0, X1 = 176, 500
    sx = scale(0.3, 1.0, X0, X1)
    f.add('<circle cx="30" cy="20" r="4.5" class="fn"/>')
    f.text(42, 24, "generalist weights", "t2")
    f.add('<circle cx="184" cy="20" r="4.5" class="f1"/>')
    f.text(196, 24, "specialist bank for that group", "t2")
    top, bot = 64, 296
    for k in range(8):
        v = 0.3 + 0.1 * k
        f.vline(sx(v), top, bot, "grid")
        f.text(sx(v), bot + 20, "%.1f" % v, "tm tn", "middle")
    for i, (name, n, g, b, d) in enumerate(BANKS):
        y = 108 + i * 72
        f.text(24, y - 2, name, "tb")
        f.text(24, y + 15, "%d cell groups" % n, "tm")
        f.add('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="ln"/>' % (sx(g), y, sx(b), y))
        f.dot(sx(g), y, 5, "fn", tip="%s, generalist: %.3f" % (name, g))
        f.dot(sx(b), y, 5, "f1", tip="%s, specialist bank: %.3f" % (name, b))
        f.text(sx(b) + 12, y + 4, d, "tb tn")
        f.text(sx(g) - 12, y + 4, "%.2f" % g, "tm tn", "end")
    f.text((X0 + X1) / 2, bot + 42, "median r, held-out recordings, native noise", "tm", "middle")
    done(f, "A weight bank trained for an indicator or a cell type helps where the generalist is miscalibrated",
         "Leave-one-dataset-out, three seeds, paired per cell group. The GCaMP8 bank is the large win; the other two are small "
         "but their confidence intervals exclude zero. Banks are chosen per neuron from session metadata: no classifier that "
         "picks them from the traces passed its gate.", ["float-sim"], "design report section 8 (results/n1_*.csv)")


# A6  bank selection and the delay ensemble
def fig_ensemble():
    f = Fig("algo_banks_ensemble", 960, 400, "Top: session metadata sets a per-neuron bank map that selects one of eight weight banks. "
            "Bottom: a delay ensemble runs one ROI through three banks, aligns their outputs in time and averages them.")
    f.text(24, 26, "Choosing weights per neuron", "tb")
    f.boxtext(24, 44, 176, 56, ["session metadata", "indicator, cell type per ROI"], "box")
    f.arrow((200, 72), (276, 72))
    f.text(238, 62, "once", "tm lbl", "middle")
    f.boxtext(276, 44, 150, 56, ["bank map", "3 bits per neuron"], "box")
    f.arrow((426, 72), (490, 72))
    names = [("general", ""), ("GCaMP8", ""), ("inter-", "neurons"), ("spinal", "cord"), ("delay", "d = 2"), ("delay", "d = 4"),
             ("delay", "d = 6"), ("spare", "")]
    for i, (a, b) in enumerate(names):
        x = 490 + i * 57
        f.rect(x, 44, 53, 56, "boxhl" if i < 7 else "box", 5)
        if b:
            f.text(x + 26.5, 68, a, "tm", "middle")
            f.text(x + 26.5, 83, b, "tm", "middle")
        else:
            f.text(x + 26.5, 76, a, "tm", "middle")
    f.text(942, 122, "8 bank slots on chip, 897 words each; a slot is refilled in 5.5 µs. The contents shown are examples.", "tm", "end")
    f.hline(24, 936, 150, "grid")
    f.text(24, 180, "Delay ensemble: three answers with different waiting times, averaged", "tb")
    f.boxtext(24, 240, 150, 56, ["one ROI", "its ΔF/F sample"], "boxo")
    rows = [(204, "slot 1: bank d = 2", "rate of 67 ms ago", "hold 4 frames"), (248, "slot 2: bank d = 4", "rate of 133 ms ago", "hold 2 frames"),
            (292, "slot 3: bank d = 6", "rate of 200 ms ago", "no hold")]
    for y, a, b, c in rows:
        f.rect(246, y, 150, 36, "box")
        f.text(321, y + 22, a, "tb", "middle")
        f.arrow((174, 268), (212, 268), (212, y + 18), (246, y + 18))
        f.arrow((396, y + 18), (530, y + 18))
        f.text(463, y + 12, b, "tm lbl", "middle")
        f.rect(530, y, 124, 36, "box")
        f.text(592, y + 22, c, "t2", "middle")
        f.arrow((654, y + 18), (694, y + 18), (694, 268), (724, 268))
    f.boxtext(724, 240, 96, 56, ["average", "of the three"], "boxhl")
    f.arrow((820, 268), (848, 268))
    f.boxtext(848, 236, 96, 64, ["one rate", "per ROI,", "200 ms late"], "boxhl")
    f.text(24, 362, "Cost: three state slots per ROI, so 57,344 neurons become 19,114 ROIs. Gain over the 200 ms model alone: +0.027 r on", "t2")
    f.text(24, 380, "EXC validation, +0.042 on held-out datasets. Against the deployed 267 ms model it wins on held-out data only.", "t2")
    done(f, "Two ways the same hardware changes behaviour without a new bitstream",
         "Weight banks are data, not logic: the bank map picks one per neuron and every frame uses it. The delay ensemble uses "
         "three map entries for one ROI; the average is exact integer arithmetic and matches the reference bit for bit. "
         "It runs on the board at 19,114 ROIs.", ["fixed-sim", "board"], "design report sections 6, 8, 12.5 and 12.7")


# ---------------------------------------------------------------------------------------------------------
# B1  system
def fig_system():
    f = Fig("hw_system", 960, 372, "The host writes one frame of inputs into shared memory, starts the kernel, sleeps until just "
            "before it finishes, and reads the outputs back.")
    f.rect(16, 16, 268, 300, "lane", 10)
    f.text(32, 40, "Cortex-A53 host, one core", "tb")
    f.rect(676, 16, 268, 300, "lane", 10)
    f.text(692, 40, "FPGA kernel, 250 MHz", "tb")
    f.text(480, 40, "shared DDR memory", "tb", "middle")
    f.boxtext(32, 60, 236, 54, ["1  write inputs", "one prepared frame: 51 µs"], "boxo")
    f.boxtext(32, 146, 236, 68, ["2  start, then sleep", "wake 40 µs before the kernel", "is due, then poll"], "box")
    f.boxtext(32, 246, 236, 54, ["4  read outputs", "74 µs"], "boxa")
    f.boxtext(362, 60, 236, 54, ["x[ ]: 114,688 bytes", "57,344 × 16 bit, write-combining"], "box")
    f.boxtext(362, 246, 236, 54, ["y[ ]: 114,688 bytes", "57,344 × 16 bit, cached"], "box")
    f.boxtext(692, 60, 236, 54, ["burst reader", "128-bit AXI: 8 samples per beat"], "box")
    f.boxtext(692, 146, 236, 68, ["3  frame loop: 460 µs", "one GRU step per neuron,", "state and weights on chip"], "boxhl")
    f.boxtext(692, 246, 236, 54, ["burst writer", "128-bit AXI"], "box")
    f.arrow((268, 87), (362, 87))
    f.text(315, 79, "writes", "tm lbl", "middle")
    f.arrow((598, 87), (692, 87))
    f.text(645, 79, "bursts", "tm lbl", "middle")
    f.arrow((810, 114), (810, 146))
    f.arrow((810, 214), (810, 246))
    f.arrow((692, 273), (598, 273))
    f.text(645, 265, "bursts", "tm lbl", "middle")
    f.arrow((362, 273), (268, 273))
    f.text(315, 265, "reads", "tm lbl", "middle")
    f.arrow((268, 166), (692, 166))
    f.text(480, 158, "register write: RUN_FRAME, neuron count", "t2 lbl", "middle")
    f.arrow((692, 194), (268, 194))
    f.text(480, 212, "done flag, polled (an interrupt is wired but slower)", "t2 lbl", "middle")
    f.text(480, 346, "Steps 1 to 4 together: 586 µs median, 614 µs at the 99th percentile, once every 33,333 µs.", "tb", "middle")
    done(f, "The data path: two memory copies on the host around one kernel call",
         "The kernel reads and writes DDR itself, so the host only fills one buffer and empties another. The input buffer is mapped "
         "write-combining (fast to fill), the output buffer cached and invalidated after each call (fast to read). With the input "
         "written as one prepared frame, the two copies fell from 1,329 µs to 125 µs. Every output of every measured frame matched the golden outputs.",
         ["board"], "sw/board/sagru_host2.cpp; results/overnight/o1_host.csv, o2_board_c8.csv")


# B2  kernel datapath
def fig_kernel():
    f = Fig("hw_kernel_datapath", 960, 536, "Inside the kernel: one multiplier array is shared by all neurons. Each neuron takes two "
            "clock cycles with eight state columns per cycle, against four cycles with four columns before.")
    f.arrow((649, 48), (649, 22), (114, 22), (114, 48))
    f.text(380, 15, "new state written back; the same neuron reads it again one frame (33.3 ms) later", "t2", "middle")
    f.boxtext(24, 48, 180, 64, ["state memory", "57,344 × 192 bit", "42 URAM blocks"], "box")
    f.boxtext(264, 48, 230, 128, ["multiplier array", "48 gate rows × 8 state columns", "= 384 multiplies per clock cycle,", "2 cycles per neuron"], "boxhl", lh=18)
    f.boxtext(554, 48, 190, 128, ["gate update", "σ and tanh from tables,", "blend old and new state,", "readout"], "box", lh=18)
    f.boxtext(800, 84, 144, 56, ["y[n], 16 bit", "to the burst writer"], "boxa")
    f.boxtext(24, 208, 180, 52, ["bank map", "3 bit per neuron"], "box")
    f.boxtext(264, 208, 230, 52, ["8 weight banks", "small LUT memories"], "box")
    f.boxtext(24, 300, 180, 52, ["x[n], 16 bit", "from the burst reader"], "boxo")
    f.arrow((204, 80), (264, 80))
    f.text(234, 72, "h", "tb lbl", "middle")
    f.arrow((494, 112), (554, 112))
    f.text(524, 104, "48 sums", "tm lbl", "middle")
    f.arrow((744, 112), (800, 112))
    f.arrow((204, 234), (264, 234))
    f.text(234, 226, "bank", "tm lbl", "middle")
    f.arrow((379, 208), (379, 176))
    f.text(389, 196, "weights", "tm lbl")
    f.arrow((494, 234), (600, 234), (600, 176))
    f.text(504, 252, "biases, input and readout weights", "tm lbl")
    f.arrow((204, 326), (716, 326), (716, 176))
    f.text(452, 318, "the neuron's new sample", "tm lbl", "middle")
    # timing strip
    f.hline(24, 936, 376, "grid")
    f.text(24, 400, "What changed in the 8-column kernel: the same pipeline, half the clock cycles per neuron", "tb")
    X0, cw = 200, 36
    for k in range(17):
        f.vline(X0 + k * cw, 432, 438, "axis")
    f.text(X0, 427, "0", "tm tn", "middle")
    f.text(X0 + 16 * cw, 427, "16 clock cycles = 64 ns", "tm tn", "end")
    rows = [(446, 4, "4 columns per cycle", "919 µs per frame", "box"), (484, 2, "8 columns per cycle", "460 µs per frame", "f1")]
    for y, c, a, b, cls in rows:
        f.text(24, y + 17, a, "tb")
        for k in range(16 // c):
            x = X0 + k * c * cw
            f.rect(x + 1, y, c * cw - 2, 24, cls, 4, tip="neuron %d: %d cycles = %d ns" % (k, c, 4 * c))
            if c * cw - 2 > 30:
                f.text(x + c * cw / 2, y + 16.5, "neuron %d" % k if c == 4 else "n%d" % k, "t2" if cls == "box" else "tw", "middle")
        f.text(X0 + 16 * cw + 14, y + 17, b, "tb tn")
    f.text(X0, 528, "The pipeline is 44 stages deep and takes a new chunk every 4 ns, so about 22 neurons are in flight at once.", "tm")
    done(f, "Inside the kernel: one multiplier array, shared by 57,344 neurons",
         "The loop walks the neurons in order. For each it reads the 192-bit state and the bank number, multiplies the state by "
         "the bank's recurrent weights in chunks, then updates the gates and writes the state back. Doubling the chunk from 4 to 8 "
         "columns costs 192 more DSP blocks (288 to 480) and halves the frame time; 57,344 × 2 cycles × 4 ns = 459 µs, and the "
         "board measures 460 µs.", ["board", "post-impl"], "hls/src/sagru_kernel.h; results/overnight/o2_board_c8.csv")


# B3  state memory
def fig_memory():
    f = Fig("hw_state_memory", 540, 372, "The hidden state of 57,344 neurons fills 42 of the device's 64 URAM blocks: three blocks "
            "side by side hold one 192-bit state word, fourteen rows hold 57,344 words.")
    gx, gy, cw, ch, gap = 40, 70, 46, 15, 3
    f.text(24, 30, "one neuron: 16 × 12 bit = 192 bit", "tb")
    f.path([(gx, 44), (gx, 38), (gx + 3 * cw + 2 * gap, 38), (gx + 3 * cw + 2 * gap, 44)], "dim")
    for c in range(3):
        f.text(gx + c * (cw + gap) + cw / 2, 62, "72 bit", "tm", "middle")
        for r in range(14):
            f.rect(gx + c * (cw + gap), gy + r * (ch + gap), cw, ch, "cell", 3)
    yb = gy + 14 * (ch + gap) - gap
    bx = gx + 3 * (cw + gap) + 6
    f.path([(bx, gy), (bx + 6, gy), (bx + 6, yb), (bx, yb)], "dim")
    f.text(bx + 16, gy + 100, "14 rows", "tb")
    f.text(bx + 16, gy + 118, "× 4,096 words", "t2")
    f.text(bx + 16, gy + 136, "= 57,344", "t2")
    f.text(bx + 16, gy + 154, "neurons", "t2")
    # 64 blocks
    X, Y, q, g2 = 352, 84, 16, 4
    f.text(X, 30, "URAM on the device", "tb")
    for i in range(64):
        cx, cy = X + (i % 8) * (q + g2), Y + (i // 8) * (q + g2)
        f.rect(cx, cy, q, q, "cell" if i < 42 else ("cellb" if i < 44 else "cell0"), 3,
               tip="block %d of 64: %s" % (i + 1, "state memory" if i < 42 else ("free, inside the 70%% budget" if i < 44 else "free, beyond the budget")))
    f.text(X, 62, "42 of 64 used (65.6%)", "t2")
    ly = Y + 8 * (q + g2) + 14
    for i, (cls, s) in enumerate((("cell", "state memory"), ("cellb", "left in the 70% budget"), ("cell0", "beyond the budget"))):
        f.rect(X, ly + i * 20 - 10, 11, 11, cls, 2.5)
        f.text(X + 18, ly + i * 20, s, "t2")
    done(f, "Capacity is set by memory: 42 URAM blocks hold exactly 57,344 states",
         "A URAM block stores 4,096 words of 72 bits. The 192-bit state needs three blocks side by side, and the 70% resource "
         "budget allows 44 blocks, so 14 rows fit and a 15th does not. A 9-bit state would need two blocks per word and hold 86,016 "
         "neurons in the same 42 blocks, but it failed its accuracy gate.", ["post-impl", "analytic"],
         "results/postimpl_v3a_c8_utilization.rpt; design report sections 5 and 13")


# B4  resources
def fig_resources():
    f = Fig("hw_resources", 540, 372, "Share of each FPGA resource used by the design: URAM at 65.6% is close to the 70% budget, "
            "everything else is below 40%.")
    X0, X1 = 124, 470
    sx = scale(0, 100, X0, X1)
    top, bot = 60, 300
    for v in (0, 25, 50, 75, 100):
        f.vline(sx(v), top, bot, "axis" if v == 0 else "grid")
        f.text(sx(v), bot + 20, "%d%%" % v, "tm tn", "middle")
    for i, (name, v) in enumerate(RESOURCES):
        y = top + 18 + i * 46
        f.text(X0 - 12, y + 15, name, "t2", "end")
        f.bar(X0, y, sx(v) - X0, 22, "f1" if name == "URAM" else "fn", tip="%s: %.1f%% of the device" % (name, v))
        if name == "URAM":
            f.text(sx(v) - 8, y + 15.5, "%.1f%%" % v, "tw tn", "end")
        else:
            f.text(sx(v) + 8, y + 15, "%.1f%%" % v, "t2 tn")
    f.vline(sx(70), top - 8, bot, "bud")
    f.text(sx(70) + 6, top - 2, "70% budget", "tb")
    f.text((X0 + X1) / 2, bot + 42, "share of the XCK26 device used", "tm", "middle")
    f.text(24, 28, "8-column kernel, as loaded on the board", "tm")
    done(f, "Logic is cheap here; the state memory is the resource that runs out",
         "Post-implementation utilization of the bitstream on the board (timing met at 250 MHz with 0.028 ns of slack). "
         "Doubling the multiplier array took DSP from 23% to 38.5%; a 16-column array would need about 77% and break the budget.",
         ["post-impl"], "results/postimpl_v3a_c8_utilization.rpt")


# B5  where the frame time goes
def fig_frame_time():
    f = Fig("hw_frame_time", 960, 268, "Time per frame at 57,344 neurons in three configurations, split into input write, kernel "
            "and output read: 2,248, 1,045 and 586 microseconds.")
    X0 = 250
    k = 0.2333
    legend(f, X0, 28, [("f2", "write inputs (host)"), ("f1", "kernel (FPGA)"), ("f3", "read outputs (host)")], "sw")
    top, bot = 48, 212
    for v in range(0, 2500, 500):
        f.vline(X0 + v * k, top, bot, "axis" if v == 0 else "grid")
        f.text(X0 + v * k, bot + 20, n0(v), "tm tn", "middle")
    for i, (name, a, b, c, p50, p99) in enumerate(PHASES):
        y = 66 + i * 50
        f.text(24, y + 15, name, "tb")
        x = X0
        segs = [(a, "f2", "write inputs"), (b, "f1", "kernel"), (c, "f3", "read outputs")]
        for j, (v, cls, lab) in enumerate(segs):
            w = v * k - (2 if j < 2 else 0)
            tip = "%s, %s: %s µs" % (name, lab, n0(v))
            if j == 2:
                f.bar(x, y, w, 22, cls, tip=tip)
            else:
                f.rect(x, y, w, 22, cls, 0, tip=tip)
            if w > tw(n0(v), 12) + 14:
                f.text(x + w / 2, y + 15.5, n0(v), "tw tn", "middle")
            x += v * k
        f.text(x + 10, y + 15, "%s µs" % n0(p50), "tb tn")
        f.text(x + 10 + tw("%s µs" % n0(p50)) + 10, y + 15, "p99 %s" % n0(p99), "tm tn")
    f.text(X0 + 1200 * k, bot + 42, "time per frame (µs, median of each phase)", "tm", "middle")
    done(f, "Where a frame's time went: first the host copies were removed, then the kernel was halved",
         "57,344 neurons, paced at 30 Hz, every output checked. At the start the host spent more time copying than the FPGA spent "
         "computing. The new host path cut the copies by 91%; the 8-column kernel then halved what was left. The whole axis is "
         "7% of the 33,333 µs frame period.", ["board"], "results/overnight/o0_profile.csv, o1_host.csv, o2_board_c8.csv")


# B6  one frame to scale, and the clock
def fig_frame_clock():
    f = Fig("hw_frame_clock", 960, 392, "One 33.3 ms frame to scale: the work takes 0.59 ms. Below, the first milliseconds enlarged, "
            "with the fabric clock raised to 250 MHz 0.6 ms before the frame and lowered to 10 MHz after the outputs are read.")
    X0, X1 = 64, 936
    sx = scale(0, 33.333, X0, X1)
    f.text(X0, 26, "One 30 Hz frame, to scale", "tb")
    f.rect(X0, 40, X1 - X0, 22, "idle", 4)
    f.rect(X0, 40, sx(0.5855) - X0, 22, "f1", 3, tip="work: 586 µs of 33,333 µs (1.8%)")
    f.text(sx(0.5855) + 10, 55.5, "work: 0.59 ms", "tb")
    f.text((sx(4.6) + X1) / 2, 55.5, "idle: 32.7 ms (98%)", "t2", "middle")
    for v in (0, 10, 20, 30, 33.3):
        f.vline(sx(v), 62, 67, "axis")
        f.text(sx(v), 82, ("%g ms" % v), "tm tn", "middle" if v < 33 else "end")
    # zoom
    z = scale(-1.0, 1.5, X0, X1)
    f.path([(sx(0), 62), (z(0), 152)], "lnthin")
    f.path([(sx(0.5855), 62), (z(0.5855), 152)], "lnthin")
    f.text(X1, 112, "enlarged below, with the millisecond before the frame", "tm", "end")
    f.text(X0, 140, "Activity", "tb")
    legend(f, z(0) + 22, 196, [("f2", "write inputs"), ("f1", "kernel"), ("f3", "read outputs")], "sw")
    y = 152
    segs = [(0, 0.0513, "f2", "write inputs: 51 µs"), (0.0513, 0.5114, "f1", "kernel: 460 µs"), (0.5114, 0.5855, "f3", "read outputs: 74 µs")]
    for a, b, cls, tip in segs:
        f.rect(z(a) + 1, y, z(b) - z(a) - 2, 22, cls, 3, tip=tip)
    f.text((z(0.0513) + z(0.5114)) / 2, y + 15.5, "kernel 460 µs", "tw", "middle")
    f.vline(z(0), 152, 300, "spk")
    f.text(z(0) - 8, 196, "frame arrives", "tb lbl", "end")
    # clock
    f.text(X0, 216, "Fabric clock", "tb")
    hiy, loy = 240, 300
    f.hline(X0, X1, loy, "grid")
    f.hline(X0, X1, hiy, "grid")
    f.text(X0 - 8, hiy + 4, "250", "tm tn", "end")
    f.text(X0 - 8, loy + 4, "10", "tm tn", "end")
    f.text(X0 - 8, loy + 20, "MHz", "tm", "end")
    f.path([(X0, loy), (z(-0.6), loy), (z(-0.28), hiy), (z(0.5855), hiy), (z(0.9055), loy), (X1, loy)], "l1")
    f.text(196, 274, "raised 0.6 ms early", "t2 lbl", "end")
    f.text(196, 290, "(takes 0.32 ms)", "t2 lbl", "end")
    f.text(z(0.9055) + 14, 274, "lowered once the", "t2 lbl")
    f.text(z(0.9055) + 14, 290, "outputs are read", "t2 lbl")
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        f.vline(z(v), 330, 335, "axis")
        f.text(z(v), 350, ("%+.1f ms" % v) if v else "0", "tm tn", "end" if v == 1.5 else ("start" if v == -1.0 else "middle"))
    f.hline(X0, X1, 330, "axis")
    f.text(X0, 380, "Whole-module power, paced: 3.78 W at a fixed 250 MHz; 3.29 W with the clock raised only around each frame.", "t2")
    done(f, "The fabric is idle 98% of the time, so the clock only needs to be fast around each frame",
         "A slow clock saves idle power but stretches the kernel. Raising the clock just before each frame is due gives both: "
         "0.62 ms at the 99th percentile and 0.49 W less than the fixed clock. The cost is host time: two clock changes add "
         "0.66 ms of CPU per frame (0.98 ms instead of 0.32 ms). Soak runs with every output checked: 0 mismatches.",
         ["board"], "results/overnight/o2_power_c8.csv, o5_clkscale*.csv, o2_board_c8_soak.csv")


# B7  power against latency
def fig_power():
    f = Fig("hw_power_latency", 540, 372, "Paced power against end-to-end latency: slowing a fixed clock trades latency for power, "
            "while raising the clock per frame reaches the lowest power at the lowest latency.")
    X0, X1, top, bot = 60, 510, 70, 300
    lx = lambda v: X0 + (math.log10(v) - math.log10(0.4)) / (math.log10(12) - math.log10(0.4)) * (X1 - X0)
    sy = scale(3.2, 3.9, bot, top)
    f.add('<circle cx="30" cy="20" r="4.5" class="f1"/>')
    f.text(42, 24, "clock fixed", "t2")
    f.add('<circle cx="136" cy="20" r="4.5" class="f2"/>')
    f.text(148, 24, "250 MHz only around each frame, 10 MHz otherwise", "t2")
    for k in range(8):
        v = 3.2 + 0.1 * k
        f.hline(X0, X1, sy(v), "grid")
        if k % 2 == 0:
            f.text(X0 - 8, sy(v) + 4, "%.1f" % v, "tm tn", "end")
    for v in (0.5, 1, 2, 5, 10):
        f.vline(lx(v), bot, bot + 5, "axis")
        f.text(lx(v), bot + 20, "%g" % v, "tm tn", "middle")
    f.text(X0, top - 12, "paced power of the module (W)", "tm")
    f.text((X0 + X1) / 2, bot + 42, "end-to-end latency, 99th percentile (ms, log scale)", "tm", "middle")
    f.path([(lx(a), sy(b)) for a, b, _ in FIXED_C4], "lnthin")
    for a, b, s in FIXED_C4:
        f.dot(lx(a), sy(b), 5, "f1", tip="4-column kernel, fixed %s: %.2f ms, %.3f W" % (s if "MHz" in s else s + " MHz", a, b))
        f.text(lx(a) + 9, sy(b) - 7, s, "tm tn")
    f.text(330, 165, "4-column kernel,", "t2")
    f.text(330, 180, "slower fixed clocks", "t2")
    f.dot(lx(FIXED_C8[0]), sy(FIXED_C8[1]), 5, "f1", tip="8-column kernel, fixed 250 MHz: %.2f ms, %.3f W" % FIXED_C8)
    f.text(lx(FIXED_C8[0]) + 10, sy(FIXED_C8[1]) + 4, "8-column kernel, 250 MHz", "t2")
    for (a, b, s), dx, anc in zip(SCALED, (10, -10), ("start", "end")):
        f.dot(lx(a), sy(b), 5, "f2", tip="%s, clock raised per frame: %.2f ms, %.3f W" % (s, a, b))
    f.text(lx(SCALED[0][0]) + 10, sy(SCALED[0][1]) + 4, "4-column kernel", "t2 lbl")
    f.text(X0 + 4, sy(SCALED[1][1]) + 23, "8-column kernel: 0.62 ms, 3.29 W", "tb lbl")
    done(f, "Clock scaling per frame breaks the trade between power and latency",
         "Each point is 1,200 paced frames at 57,344 neurons with the outputs checked. Along the grey line the clock is fixed and "
         "slower: 0.35 W saved costs 8 ms. The orange points keep the 250 MHz latency at the power of the slowest clock. "
         "Power is the whole module, read from its own sensor and averaged over 30 s.",
         ["board"], "results/overnight/o5_clock_*.csv, o5_clkscale.csv, o2_power_c8.csv")


# B8  capacity
def fig_capacity():
    f = Fig("hw_capacity", 540, 372, "Neurons processed in real time at 30 Hz: about 2,500 to 14,000 on the board's ARM cores, "
            "57,344 on the FPGA kernel.")
    X0, X1 = 176, 440
    sx = scale(0, 60000, X0, X1)
    top, bot = 60, 290
    for v in (0, 20000, 40000, 60000):
        f.vline(sx(v), top, bot, "axis" if v == 0 else "grid")
        f.text(sx(v), bot + 20, n0(v), "tm tn", "middle")
    for i, (name, v, approx) in enumerate(CAPACITY):
        y = top + 22 + i * 54
        f.text(X0 - 12, y + 15, name, "t2" if approx else "tb", "end")
        f.bar(X0, y, sx(v) - X0, 22, "fn" if approx else "f1", tip="%s: %s%s neurons" % (name, "about " if approx else "", n0(v)))
        f.text(sx(v) + 8, y + 15, ("≈ " if approx else "") + n0(v), "t2 tn" if approx else "tb tn")
    f.text((X0 + X1) / 2, bot + 42, "neurons at 30 Hz with the 99th-percentile frame under 33.3 ms", "tm", "middle")
    f.text(24, 28, "same model, same traces, outputs checked first", "tm")
    done(f, "The FPGA runs four times more neurons than all four ARM cores, and stops at memory, not time",
         "The CPU limits are interpolated from measured latencies at 100 to 30,000 neurons. The FPGA figure is a hard count: "
         "57,344 states fit on chip, and at that count a frame uses 0.61 ms of the 33.3 ms available. At 10,000 neurons the FPGA "
         "is 54 times faster than the four cores and uses about 35 times less energy per neuron-step.",
         ["board"], "design report section 7 (results/board_bench_250mhz_burst.csv)")


# ---------------------------------------------------------------------------------------------------------
# B9, B10  the two-lane kernel: where it sits on the device, and how it is built
LHARD = ("f1", "f2", "f3", "fn")              # DSP, URAM and block RAM by class: lane 0, lane 1, links, bus and control
LSOFT = ("s1t", "s2t", "f3", "fn")            # logic slices by class


def fabric(f, x0, x1, ytop, ybot, c0=0, c1=None, r0=0, r1=240, gap=0.3, frame=True):
    """Draw columns c0..c1-1 and rows r0..r1 of the placed device into the box (x0, ytop)-(x1, ybot); row 0 is at the
    bottom, as in the vendor's device view. Returns the column positions and the row scale."""
    cols = LP["cols"]
    c1 = len(cols) if c1 is None else c1
    u = (x1 - x0) / sum(COLW[k] for k in cols[c0:c1])
    X, x = {}, x0
    for i in range(c0, c1):
        X[i] = (x, COLW[cols[i]] * u)
        x += COLW[cols[i]] * u
    rh = (ybot - ytop) / float(r1 - r0)
    Y = lambda r: ybot - (r - r0) * rh

    def cell(ci, a, b, cls, g=gap, rx=0):
        if ci not in X or b <= r0 or a >= r1:
            return
        a, b = max(a, r0), min(b, r1)
        cx, w = X[ci]
        f.add('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" rx="%g" class="%s"/>'
              % (cx + g, Y(b) + g / 2, w - 2 * g, (b - a) * rh - g, rx, cls))

    if frame:
        f.rect(x0 - 3, ytop - 3, x1 - x0 + 6, ybot - ytop + 6, "fab", 3)
    for ci, a, b, k in LP["slice_runs"]:
        cell(ci, a, b, LSOFT[k])
    for kind in ("dsp", "bram", "uram"):
        h = ROWS[kind]
        for ci, sy, k in LP[kind]:
            cell(ci, sy * h, (sy + 1) * h, "site0" if k < 0 else LHARD[k])
    for ci, a, b, k in LP["chains"]:
        cell(ci, a * 2.5, b * 2.5, "chain", g=-0.2, rx=1.5)
    return X, Y, rh


def fig_lanes_fabric():
    c = LP["counts"]
    ndsp, nuram = c["dsp48e2_0"] + c["dsp48e2_1"], c["uram288_0"] + c["uram288_1"]
    nch = len(LP["chains"])
    f = Fig("hw_lanes_fabric", 960, 540, "Device view of the placed and routed two-lane kernel: lane 0 fills the lower half of the "
            "FPGA and lane 1 the upper half; each has 480 DSP blocks in 13 columns and 21 URAM blocks; the DSP blocks form "
            "%d vertical chains linked by the dedicated cascade wires." % nch)
    DX0, DX1, DT, DB = 178, 470, 56, 492
    X, Y, rh = fabric(f, DX0, DX1, DT, DB)
    f.text(DX0 - 3, 24, "Systolic lane layout, as placed and routed", "hd")
    # column marks
    dcols = [i for i, k in enumerate(LP["cols"]) if k == "dsp"]
    for i in dcols:
        f.vline(X[i][0] + X[i][1] / 2, DT - 9, DT - 4, "axis")
    f.text(DX0 - 3, DT - 14, "%d DSP columns" % len(dcols), "tm")
    ui = LP["cols"].index("uram")
    ux = X[ui][0] + X[ui][1] / 2
    f.vline(ux, DT - 16, DT - 4, "bud")
    f.text(ux, DT - 20, "URAM", "tm", "middle")
    # lane boundary and lane labels
    ym = Y(120)
    f.path([(DX0 - 46, ym), (DX1 + 3, ym)], "dash")
    f.text(DX0 - 50, ym + 4, "lane boundary", "tm", "end")
    for lane, row, cls, who in ((1, 186, "f2", "odd neurons"), (0, 66, "f1", "even neurons")):
        y = Y(row)
        name = "Lane %d" % lane
        f.rect(DX0 - 20 - tw(name, 14) - 17, y - 11, 11, 11, cls, 2.5)
        f.text(DX0 - 20, y, name, "hd", "end")
        f.text(DX0 - 20, y + 18, who, "t2", "end")
        f.text(DX0 - 20, y + 36, "%d DSP blocks" % c["dsp48e2_%d" % lane], "tm tn", "end")
        f.text(DX0 - 20, y + 52, "%d URAM blocks" % c["uram288_%d" % lane], "tm tn", "end")
        f.text(DX0 - 20, y + 68, "28,672 states", "tm tn", "end")
    f.text(DX0 - 3, DB + 22, "61 logic columns × 240 rows; the processor sits to the left", "tm")

    # zoom: a window of lane 1 with two DSP columns and the URAM column
    ZC0, ZC1, ZR0, ZR1 = 47, 58, 150, 235
    ZX0, ZX1, ZT, ZB = 532, 812, 56, 262
    zx0, zx1 = X[ZC0][0], X[ZC1 - 1][0] + X[ZC1 - 1][1]
    f.rect(zx0 - 1.5, Y(ZR1) - 1.5, zx1 - zx0 + 3, Y(ZR0) - Y(ZR1) + 3, "zoom", 2)
    f.path([(zx1 + 1.5, Y(ZR1) - 1.5), (ZX0 - 3, ZT - 3)], "zl")
    f.path([(zx1 + 1.5, Y(ZR0) + 1.5), (ZX0 - 3, ZB + 3)], "zl")
    f.text(ZX0 - 3, 24, "Close-up of lane 1: multipliers and state memory", "hd")
    ZX, ZY, zrh = fabric(f, ZX0, ZX1, ZT, ZB, ZC0, ZC1, ZR0, ZR1, gap=0.9)
    f.rect(ZX0 - 3, ZT - 3, ZX1 - ZX0 + 6, ZB - ZT + 6, "zoom", 3)
    # the running sum moves up each chain
    for ci, a, b, k in LP["chains"]:
        if ci in ZX and a * 2.5 >= ZR0 and b * 2.5 <= ZR1:
            cx = ZX[ci][0] + ZX[ci][1] / 2
            y0, y1 = ZY(a * 2.5) - 5, ZY(b * 2.5) + 6
            f.add('<path d="M%.1f,%.1f L%.1f,%.1f" stroke="#ffffff" stroke-width="1.6" fill="none"/>' % (cx, y0, cx, y1 + 5))
            f.add('<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" fill="#ffffff"/>' % (cx - 4.5, y1 + 7, cx, y1, cx + 4.5, y1 + 7))
    # notes beside the close-up
    nx = ZX1 + 16
    zd = [i for i in range(ZC0, ZC1) if LP["cols"][i] == "dsp"]
    one = [ch for ch in LP["chains"] if ch[0] == zd[-1] and ch[1] * 2.5 >= ZR0 and ch[2] * 2.5 <= ZR1][-1]
    cy = (ZY(one[1] * 2.5) + ZY(one[2] * 2.5)) / 2
    f.path([(ZX[zd[-1]][0] + ZX[zd[-1]][1] + 2, cy), (nx - 4, cy)], "lnthin")
    for i, t in enumerate(("one chain:", "8 multiply-add", "blocks, one", "8-term sum")):
        f.text(nx, cy - 22 + i * 16, t, "tb" if i == 0 else "t2")
    um = [sy for ci, sy, k in LP["uram"] if k == 1 and ZR0 <= sy * 3.75 and (sy + 1) * 3.75 <= ZR1]
    uy = (ZY(min(um) * 3.75) + ZY((max(um) + 1) * 3.75)) / 2
    f.path([(ZX[ui][0] + ZX[ui][1] + 2, uy), (nx - 4, uy)], "lnthin")
    for i, t in enumerate(("state memory:", "URAM blocks,", "one column on", "the device")):
        f.text(nx, uy - 22 + i * 16, t, "tb" if i == 0 else "t2")
    f.text(ZX0 - 3, ZB + 24, "The running sum moves up the column on the dedicated cascade wire,", "t2")
    f.text(ZX0 - 3, ZB + 41, "one register per block. No sum crosses to another column.", "t2")

    # legend
    lx, ly = ZX0 - 3, 344
    for j, (a, b, s) in enumerate((("f1", "s1t", "Lane 0"), ("f2", "s2t", "Lane 1"))):
        x = lx + j * 104
        f.rect(x, ly - 10, 11, 11, a, 2.5)
        f.rect(x + 14, ly - 10, 11, 11, b, 2.5)
        f.text(x + 32, ly, s, "tb")
    f.text(lx + 216, ly, "solid: DSP, URAM, block RAM", "tm")
    f.text(lx + 216, ly + 16, "faint: logic and weight memories", "tm")
    f.rect(lx, ly + 24, 11, 11, "f3", 2.5)
    f.text(lx + 18, ly + 34, "reader, splitter, merger, writer, FIFOs", "t2")
    f.rect(lx, ly + 44, 11, 11, "fn", 2.5)
    f.text(lx + 18, ly + 54, "bus ports, control, weight loading", "t2")
    f.rect(lx + 0.5, ly + 64.5, 10, 10, "site0", 0)
    f.text(lx + 18, ly + 74, "unused site", "t2")
    f.rect(lx + 110.5, ly + 64.5, 10, 10, "chain", 1.5)
    f.text(lx + 128, ly + 74, "one cascade chain", "t2")

    # the numbers
    sy = 458
    f.hline(lx, 936, sy - 22, "grid")
    stats = ((n0(ndsp), "of 1,248 DSP blocks", "%d linked in %d chains" % (LP["cascaded"], nch)),
             ("%d" % nuram, "of 64 URAM blocks", "the whole state memory"),
             ("+0.002 ns", "slack at 250 MHz", "not yet run on the board"))
    for j, (big, a, b) in enumerate(stats):
        x = lx + j * 138
        f.text(x, sy + 8, big, "big")
        f.text(x, sy + 28, a, "t2")
        f.text(x, sy + 45, b, "tm")
    done(f, "On the device: two lanes, each beside its half of the state memory",
         "Every coloured cell is a site the routed design uses. Lane 0 (even neuron addresses) fills the lower half and lane 1 "
         "(odd addresses) the upper half, each with 480 DSP blocks and 21 URAM blocks; one of lane 1's URAM blocks sits just "
         "below the boundary. Of the 960 DSP blocks, 702 take their running sum from the block below over the cascade wire: "
         "48 chains of 8 per lane for the recurrent sums and one chain of 16 for the readout. The lanes meet only through the "
         "splitter and the merger. Timing is met at 250 MHz with 0.002 ns to spare, and the path that limits it is the pipeline's "
         "stall signal, which still spans a whole lane. This bitstream has not run on the board yet.",
         ["post-impl"], "report/figures/lanes_placement.json (extract_placement.tcl on the routed checkpoint); results/postimpl_v4_lanes_*.rpt")


# vertical layout of the kernel diagram: the standalone figure, and the tighter form used inside the slide
KSTD = dict(title=22, lanes=(36, 162), LH=118, hdr=22, by=44, bh=44, lh=16, yin=104, fb=10, div=292, ctitle=316, BY=366, BH=46,
            hlab=30, harr=24, wy=24, wh=26, bank=62, footer=526)
KSLIDE = dict(title=None, lanes=(36, 140), LH=96, hdr=19, by=36, bh=36, lh=14, yin=87, fb=8, div=246, ctitle=266, BY=310, BH=40,
              hlab=27, harr=21, wy=16, wh=22, bank=None, footer=None)


def draw_lanes_kernel(f, P):
    """The two-lane kernel: the frame's path on top, one chain below. P gives the vertical positions."""

    def fifo(x, y):
        """A small queue symbol centred on (x, y)."""
        for k in range(3):
            f.rect(x - 12 + k * 8, y - 7, 8, 14, "fifo", 0)

    # the frame path
    LX0, LX1, LH = 290, 688, P["LH"]
    lanes = ((0, P["lanes"][0], "boxhl", "even neuron addresses"), (1, P["lanes"][1], "boxo", "odd neuron addresses"))
    mid = (P["lanes"][0] + P["lanes"][1] + LH) / 2.0
    f.boxtext(24, mid - 34, 92, 68, ["reader", "8 samples per", "bus word"], "boxa")
    f.boxtext(152, mid - 34, 84, 68, ["splitter", "even | odd"], "boxa")
    f.boxtext(742, mid - 34, 84, 68, ["merger", "back in", "order"], "boxa")
    f.boxtext(862, mid - 34, 74, 68, ["writer", "8 per", "bus word"], "boxa")
    f.arrow((116, mid), (152, mid))
    f.arrow((826, mid), (862, mid))
    bx, bw = (LX0 + 14, LX0 + 134, LX0 + 288), (98, 132, 96)
    for lane, y, cls, who in lanes:
        by, bh = y + P["by"], P["bh"]
        yin, yout, ys = y + P["yin"], by + bh / 2.0, mid + (-18 if lane == 0 else 18)
        gx = bx[2] + bw[2] / 2.0                                   # centre of the gate update
        mx = bx[0] + bw[0] / 2.0                                   # centre of the state memory
        f.rect(LX0, y, LX1 - LX0, LH, cls, 8)
        f.text(LX0 + 14, y + P["hdr"], "Lane %d" % lane, "hd")
        f.text(LX0 + 14 + tw("Lane 0", 14) + 10, y + P["hdr"], who, "t2")
        f.boxtext(bx[0], by, bw[0], bh, ["state memory", "21 URAM"], "box", lh=P["lh"])
        f.boxtext(bx[1], by, bw[1], bh, ["48 chains × 8", "multiply-add blocks"], "box", lh=P["lh"])
        f.boxtext(bx[2], by, bw[2], bh, ["gate update", "σ, tanh, readout"], "box", lh=P["lh"])
        f.arrow((bx[0] + bw[0], yout), (bx[1], yout))
        f.arrow((bx[1] + bw[1], yout), (bx[2], yout))
        # new state back to the memory, over the top
        f.arrow((gx, by), (gx, by - P["fb"]), (mx, by - P["fb"]), (mx, by))
        f.text(gx - 8, by - P["fb"] - 5, "new state", "tm", "end")
        # the sample comes in below and goes to the gate update; the result leaves to the right
        f.arrow((236, ys), (252, ys), (252, yin), (gx, yin), (gx, by + bh))
        fifo(270, yin)
        f.text(LX0 + 14, yin - 5, "the neuron's new sample", "tm")
        f.arrow((bx[2] + bw[2], yout), (726, yout), (726, ys), (742, ys))
        fifo(708, yout)
    f.text(270, lanes[0][1] + P["yin"] - 13, "FIFO", "tm", "middle")
    f.text(708, lanes[0][1] + P["by"] + P["bh"] / 2.0 - 13, "FIFO", "tm", "middle")
    if P["title"]:
        f.text(24, P["title"], "One frame through the two-lane kernel", "hd")
        f.text(936, P["title"], "The lanes share nothing during a frame: they meet only through the FIFOs.", "t2", "end")

    # one chain
    f.hline(24, 936, P["div"], "grid")
    f.text(24, P["ctitle"], "Inside a lane: one of its 48 systolic chains", "hd")
    f.text(936, P["ctitle"], "The sum goes to the next block only, with one register per block.", "t2", "end")
    BX, BW, BG, BY, BH = 142, 68, 17, P["BY"], P["BH"]
    wy, wh = P["wy"], P["wh"]
    f.text(24, BY - 16, "state values", "tb")
    f.text(24, BY, "8 of the 16 per cycle", "tm")
    f.text(24, BY + BH / 2.0 + 5, "running sum", "tb")
    f.text(24, BY + BH / 2.0 + 21, "on the cascade wire", "tm")
    f.text(24, BY + BH + wy + 14, "weights", "tb")
    f.text(24, BY + BH + wy + 30, "for 8 banks, kept", "tm")
    f.text(24, BY + BH + wy + 46, "beside each block", "tm")
    for j in range(8):
        x = BX + j * (BW + BG)
        f.rect(x, BY, BW, BH, "boxhl", 6)
        f.text(x + BW / 2.0, BY + BH / 2.0 - 3, "h[%d] × w[%d]" % (j, j), "tb", "middle")
        f.text(x + BW / 2.0, BY + BH / 2.0 + 14, "+ sum", "t2", "middle")
        f.arrow((x + BW / 2.0, BY - P["harr"]), (x + BW / 2.0, BY))
        f.text(x + BW / 2.0, BY - P["hlab"], "h[%d]" % j, "mono", "middle")
        f.rect(x + 9, BY + BH + wy, BW - 18, wh, "box", 4)
        f.text(x + BW / 2.0, BY + BH + wy + wh / 2.0 + 4, "w[%d]" % j, "mono", "middle")
        f.arrow((x + BW / 2.0, BY + BH + wy), (x + BW / 2.0, BY + BH))
        if j:
            f.add('<path d="M%.1f,%.1f L%.1f,%.1f" class="l1t"/>' % (x - BG, BY + BH / 2.0, x - 7, BY + BH / 2.0))
            f.add('<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" class="ah1"/>' % (x - 8, BY + BH / 2.0 - 3.5, x, BY + BH / 2.0, x - 8, BY + BH / 2.0 + 3.5))
    f.add('<path d="M%.1f,%.1f L%.1f,%.1f" class="l1t"/>' % (BX - 22, BY + BH / 2.0, BX - 7, BY + BH / 2.0))
    f.add('<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" class="ah1"/>' % (BX - 8, BY + BH / 2.0 - 3.5, BX, BY + BH / 2.0, BX - 8, BY + BH / 2.0 + 3.5))
    xe = BX + 8 * (BW + BG) - BG
    f.add('<path d="M%.1f,%.1f L%.1f,%.1f" class="l1t"/>' % (xe, BY + BH / 2.0, xe + 19, BY + BH / 2.0))
    f.add('<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" class="ah1"/>' % (xe + 18, BY + BH / 2.0 - 3.5, xe + 26, BY + BH / 2.0, xe + 18, BY + BH / 2.0 + 3.5))
    f.boxtext(xe + 26, BY - 8, 936 - xe - 26, BH + 16, ["add the sums", "of the 2 cycles,", "then the gates"], "box", lh=15)
    if P["bank"]:
        # the bank number travels with the neuron
        yb = BY + BH + P["bank"]
        f.path([(BX + BW / 2.0, yb), (BX + 7 * (BW + BG) + BW / 2.0, yb)], "lnthin")
        for j in range(8):
            x = BX + j * (BW + BG) + BW / 2.0
            f.path([(x, yb), (x, BY + BH + wy + wh)], "lnthin")
        f.text(BX + 4 * (BW + BG) - BG / 2.0, yb + 16, "the neuron's bank number moves along with it and picks the weight at each block", "tm", "middle")
    if P["footer"]:
        f.text(24, P["footer"], "Two lanes at 2 clock cycles per neuron finish one neuron every 4 ns: 57,344 neurons in 229 µs (expected; the single "
               "datapath measures 460 µs).", "t2")


def fig_lanes_kernel():
    f = Fig("hw_lanes_kernel", 960, 540, "Architecture of the two-lane kernel: a reader and a splitter feed two identical lanes through "
            "FIFOs, a merger and a writer collect the outputs; inside a lane, 48 chains of 8 multiply-add blocks compute the "
            "recurrent sums, each block adding one product to the running sum of the block before it.")
    draw_lanes_kernel(f, KSTD)
    done(f, "The two-lane kernel: two complete datapaths, joined only by FIFOs",
         "Neuron address a goes to lane a mod 2. Each lane owns half of the state memory, its own copy of every weight memory and "
         "480 DSP blocks: 48 chains of 8 for the recurrent sums, a chain of 16 for the readout and 80 single blocks in the gate "
         "update. In a chain every block multiplies one state value by its weight and adds the running sum handed up by the block "
         "below, so the sum never leaves its DSP column. A neuron takes two clock cycles in its lane (state columns 0 to 7, then 8 "
         "to 15). C simulation is bit-exact; the 229 µs is 57,344 × 4 ns, not a measurement.",
         ["fixed-sim", "post-impl", "analytic"], "hls/src/sagru_lanes.cpp; report/figures/lanes_placement.json")


# ---------------------------------------------------------------------------------------------------------
# The same two figures in the dark style of the presentation deck (not part of the report page)
DECKFIGS = {}


def fig_lanes_kernel_deck():
    """The kernel architecture for a dark slide. The top of the frame is left empty on purpose: the slide's own
    text goes there (top right), so the diagram uses the tighter layout and starts lower."""
    f = Fig("hw_lanes_kernel_dark", 960, 540, "Architecture of the two-lane kernel on a dark background, with the top of the frame left "
            "empty for the slide's text: a reader and a splitter feed two identical lanes through FIFOs, a merger and a writer "
            "collect the outputs; below, one of a lane's 48 chains of 8 multiply-add blocks.")
    L, R, top = 44, 916, 158
    g = Fig(f.name, 960, 540, "")
    draw_lanes_kernel(g, KSLIDE)
    s = (R - L) / 912.0
    f.add('<g transform="translate(%.2f,%.2f) scale(%.4f)">%s</g>' % (L - 24 * s, top - 36 * s, s, "\n".join(g.el)))
    DECKFIGS[f.name] = f


# ---------------------------------------------------------------------------------------------------------
PAGE_CSS = """
/* layout: one column of figure plates; charts pair up on wide screens */
:root{
--plane:%(plane0)s;--surface:%(surface0)s;--ink:%(ink0)s;--ink2:%(ink20)s;--muted:%(muted0)s;--grid:%(grid0)s;--axis:%(axis0)s;
--box:%(box0)s;--boxs:%(boxs0)s;--lane:%(lane0)s;--s1:%(s10)s;--s2:%(s20)s;--s3:%(s30)s;--hl:%(hl0)s;--hl2:%(hl20)s;--hl3:%(hl30)s;--neutral:%(neutral0)s;
--sans:FONTSANS;--cond:"IBM Plex Sans Condensed",FONTSANS;--mono:FONTMONO}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;
--plane:%(plane1)s;--surface:%(surface1)s;--ink:%(ink1)s;--ink2:%(ink21)s;--muted:%(muted1)s;--grid:%(grid1)s;--axis:%(axis1)s;
--box:%(box1)s;--boxs:%(boxs1)s;--lane:%(lane1)s;--s1:%(s11)s;--s2:%(s21)s;--s3:%(s31)s;--hl:%(hl1)s;--hl2:%(hl21)s;--hl3:%(hl31)s;--neutral:%(neutral1)s}}
:root[data-theme="dark"]{color-scheme:dark;
--plane:%(plane1)s;--surface:%(surface1)s;--ink:%(ink1)s;--ink2:%(ink21)s;--muted:%(muted1)s;--grid:%(grid1)s;--axis:%(axis1)s;
--box:%(box1)s;--boxs:%(boxs1)s;--lane:%(lane1)s;--s1:%(s11)s;--s2:%(s21)s;--s3:%(s31)s;--hl:%(hl1)s;--hl2:%(hl21)s;--hl3:%(hl31)s;--neutral:%(neutral1)s}
body{background:var(--plane);color:var(--ink);font-family:var(--sans);font-size:15px;line-height:1.5}
.wrap{max-width:1060px;margin:0 auto;padding-block:36px 72px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:28px}
header{display:flex;flex-direction:column;gap:10px}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font-family:var(--cond);font-weight:600;font-size:clamp(28px,5vw,40px);line-height:1.1;margin:0;text-wrap:balance}
.lede{max-width:66ch;color:var(--ink2);margin:0;font-size:16px}
nav{display:flex;flex-wrap:wrap;gap:8px}
nav a{font-family:var(--mono);font-size:12.5px;color:var(--ink);text-decoration:none;border:1px solid var(--boxs);border-radius:999px;padding:5px 12px;background:var(--surface)}
nav a:hover{border-color:var(--s1)}
nav a:focus-visible,summary:focus-visible{outline:2px solid var(--s1);outline-offset:2px}
section{display:flex;flex-direction:column;gap:20px;scroll-margin-top:16px}
.part{display:flex;flex-direction:column;gap:6px;border-top:2px solid var(--ink);padding-top:14px}
h2{font-family:var(--cond);font-weight:600;font-size:26px;line-height:1.15;margin:0}
.part p{margin:0;max-width:70ch;color:var(--ink2)}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%%,430px),1fr));gap:20px;align-items:start}
figure{margin:0;background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:18px 18px 14px;display:flex;flex-direction:column;gap:10px;min-width:0}
figure h3{font-family:var(--sans);font-weight:600;font-size:16px;line-height:1.3;margin:0;text-wrap:balance}
.num{font-family:var(--mono);font-size:12px;color:var(--muted);letter-spacing:.04em}
.scroll{overflow-x:auto;min-width:0}
svg.fg{display:block;width:100%%;height:auto}
figcaption{color:var(--ink2);font-size:13.5px;line-height:1.5;max-width:92ch}
.meta{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:baseline;font-family:var(--mono);font-size:11.5px;color:var(--muted)}
.ev{border:1px solid var(--boxs);border-radius:4px;padding:1px 6px;color:var(--ink2);white-space:nowrap}
.src{overflow-wrap:anywhere;min-width:0}
details{font-size:13px}
summary{cursor:pointer;color:var(--ink2);font-family:var(--mono);font-size:12px;width:fit-content}
.tbl{overflow-x:auto;margin-top:8px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:12.5px}
th,td{text-align:right;padding:3px 12px 3px 0;border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--ink2)}
footer{color:var(--muted);font-size:12.5px;max-width:80ch}
footer code,figcaption code{font-family:var(--mono);font-size:.92em}
#tip{position:fixed;z-index:20;pointer-events:none;background:var(--ink);color:var(--plane);font-size:12px;line-height:1.35;padding:5px 8px;border-radius:5px;max-width:260px}
[data-tip]{cursor:default}
""" % {k + str(i): v[i] for k, v in TOK.items() for i in (0, 1)}
PAGE_CSS = PAGE_CSS.replace("FONTSANS", FONT).replace("FONTMONO", MONO)

EV_TEXT = {"board": "measured on the KV260", "fixed-sim": "bit-exact fixed-point model", "float-sim": "floating-point model",
           "post-impl": "Vivado implementation report", "analytic": "from a formula", "HLS-est": "synthesis estimate"}

TABLES = {}


def table(name, head, rows):
    h = "<tr>" + "".join("<th>%s</th>" % esc(c) for c in head) + "</tr>"
    b = "".join("<tr>" + "".join("<td>%s</td>" % esc(c) for c in r) + "</tr>" for r in rows)
    TABLES[name] = '<details><summary>Data table</summary><div class="tbl"><table>%s%s</table></div></details>' % (h, b)


def figure_html(name, num):
    c, f = CAPS[name], FIGS[name]
    ev = "".join('<span class="ev" title="%s">%s</span>' % (EV_TEXT[e], e) for e in c["ev"])
    return ('<figure id="%s"><span class="num">%s</span><h3>%s</h3><div class="scroll">%s</div><figcaption>%s</figcaption>%s'
            '<div class="meta">%s<span class="src">%s</span></div></figure>'
            % (name.replace("_", "-"), num, esc(c["title"]), f.inline(), esc(c["caption"]), TABLES.get(name, ""), ev, esc(c["src"])))


def main():
    for fn in (fig_example, fig_delay, fig_gru, fig_noise, fig_banks, fig_ensemble, fig_system, fig_kernel, fig_memory,
               fig_resources, fig_frame_time, fig_frame_clock, fig_power, fig_capacity, fig_lanes_fabric, fig_lanes_kernel):
        fn()
    table("algo_accuracy_noise", ["Noise level", "Deployed GRU", "Middle half of the groups", "CNN reference"],
          [("native" if i == 0 else "ν = " + LEVELS[i], "%.3f" % R_GRU[i], "%.3f to %.3f" % IQR_GRU[i], "%.3f" % R_CNN[i]) for i in range(5)])
    table("algo_bank_gain", ["Group", "Cell groups", "Generalist", "Specialist bank", "Gain"],
          [(a, b, "%.3f" % c, "%.3f" % d, e) for a, b, c, d, e in BANKS])
    table("hw_frame_time", ["Configuration", "Write inputs (µs)", "Kernel (µs)", "Read outputs (µs)", "End to end p50 (µs)", "p99 (µs)"],
          [(a, "%.1f" % b, "%.1f" % c, "%.1f" % d, "%.1f" % e, "%.1f" % g) for a, b, c, d, e, g in PHASES])
    table("hw_power_latency", ["Configuration", "p99 (ms)", "Paced power (W)"],
          [("4-column kernel, fixed " + (s if "MHz" in s else s + " MHz"), "%.2f" % a, "%.3f" % b) for a, b, s in FIXED_C4]
          + [("8-column kernel, fixed 250 MHz", "%.2f" % FIXED_C8[0], "%.3f" % FIXED_C8[1])]
          + [(s + ", clock raised per frame", "%.2f" % a, "%.3f" % b) for a, b, s in SCALED])
    table("hw_capacity", ["Platform", "Neurons at 30 Hz"], [(a, ("about " if c else "") + n0(b)) for a, b, c in CAPACITY])
    table("hw_resources", ["Resource", "Share of the device"], [(a, "%.1f%%" % b) for a, b in RESOURCES])

    for name, f in FIGS.items():
        open(os.path.join(HERE, name + ".svg"), "w", encoding="utf-8", newline="\n").write(f.standalone())
    # dark versions for the presentation deck
    fig_lanes_kernel_deck()
    DECKFIGS["hw_lanes_fabric_dark"] = FIGS["hw_lanes_fabric"]
    for name, f in DECKFIGS.items():
        open(os.path.join(HERE, name + ".svg"), "w", encoding="utf-8", newline="\n").write(f.standalone(deck=True))

    A = ["algo_example_trace", "algo_delay_zoom", "algo_gru_step", ("algo_accuracy_noise", "algo_bank_gain"), "algo_banks_ensemble"]
    B = ["hw_system", "hw_kernel_datapath", ("hw_state_memory", "hw_resources"), "hw_frame_time", "hw_frame_clock",
         ("hw_power_latency", "hw_capacity"), "hw_lanes_fabric", "hw_lanes_kernel"]
    order = []

    def block(items, prefix):
        out, k = [], 0
        for it in items:
            if isinstance(it, tuple):
                cells = []
                for n in it:
                    k += 1
                    order.append((n, "%s%d" % (prefix, k)))
                    cells.append(figure_html(n, "%s%d" % (prefix, k)))
                out.append('<div class="pair">%s</div>' % "".join(cells))
            else:
                k += 1
                order.append((it, "%s%d" % (prefix, k)))
                out.append(figure_html(it, "%s%d" % (prefix, k)))
        return "\n".join(out)

    a_html, b_html = block(A, "A"), block(B, "B")
    page = """<title>SA-GRU KV260 Figures</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600&display=swap">
<style>%s%s</style>
<div class="wrap">
<header>
<span class="eyebrow">SA-GRU on the Kria KV260 · figures</span>
<h1>From a fluorescence trace to a spike rate, for 57,344 neurons every 33 ms</h1>
<p class="lede">Sixteen figures in two parts: what the model computes, and how the FPGA runs it. Every number comes from the design report or its result files; the tag under each figure says how it was obtained.</p>
<nav aria-label="Parts"><a href="#algorithm">A · Algorithm</a><a href="#hardware">B · Hardware pipeline</a></nav>
</header>
<section id="algorithm">
<div class="part"><h2>A · Algorithm</h2><p>A small recurrent network reads each neuron's fluorescence one frame at a time and reports its spike rate a quarter of a second later. The weights can be swapped per neuron.</p></div>
%s
</section>
<section id="hardware">
<div class="part"><h2>B · Hardware pipeline</h2><p>One multiplier array on the FPGA serves every neuron in turn. The host's job is two memory copies and a short sleep; the state never leaves the chip.</p></div>
%s
</section>
<footer>Each figure is also a standalone file in <code>report/figures/</code> (SVG and PNG), rebuilt by <code>build_figures.py</code>. Evidence tags: board = measured on the KV260; fixed-sim = bit-exact fixed-point model; float-sim = floating-point model; post-impl = Vivado report; analytic = from a formula.</footer>
</div>
<div id="tip" hidden></div>
<script>
(function(){var t=document.getElementById('tip');
function show(e){var el=e.target.closest&&e.target.closest('[data-tip]');if(!el){t.hidden=true;return;}
t.textContent=el.getAttribute('data-tip');t.hidden=false;
var x=Math.min(e.clientX+14,window.innerWidth-t.offsetWidth-8),y=e.clientY+16;
if(y+t.offsetHeight>window.innerHeight-8)y=e.clientY-t.offsetHeight-10;
t.style.left=Math.max(8,x)+'px';t.style.top=y+'px';}
document.addEventListener('pointermove',show);document.addEventListener('pointerdown',show);
document.addEventListener('scroll',function(){t.hidden=true;},true);})();
</script>
""" % (PAGE_CSS, SVG_CSS, a_html, b_html)
    open(os.path.join(HERE, "visuals.html"), "w", encoding="utf-8", newline="\n").write(page)

    md = ["# Figures", "", "Built by `build_figures.py` (`python report/figures/build_figures.py`). Each figure exists as `<name>.svg` "
          "and `<name>.png`; `visuals.html` shows all of them on one page. The numbers are copied from the design report and the "
          "result files named below.", "", "| | File | What it shows | Evidence | Source |", "|---|---|---|---|---|"]
    for n, num in order:
        c = CAPS[n]
        md.append("| %s | `%s.svg` | %s | %s | %s |" % (num, n, c["title"], ", ".join("[%s]" % e for e in c["ev"]), c["src"]))
    md += ["", "For the presentation deck (dark style, not on the page): `hw_lanes_kernel_dark` and `hw_lanes_fabric_dark`. The kernel "
           "one leaves the top of the frame empty for the slide's own text. Their PNGs are rendered with "
           "`python report/figures/render_png.py hw_lanes_kernel_dark hw_lanes_fabric_dark --fonts <folder>`, where the folder holds "
           "the deck's typefaces (Space Grotesk, Space Mono) as .woff2 files; the fonts are not kept in the repository."]
    open(os.path.join(HERE, "README.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("figures:", len(FIGS), "page bytes:", len(page.encode("utf-8")))


if __name__ == "__main__":
    main()
