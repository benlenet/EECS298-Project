"""Render figure SVGs to PNG with headless Edge or Chrome.

    python report/figures/render_png.py hw_lanes_kernel_dark hw_lanes_fabric_dark [--scale 2] [--fonts <dir>]

Each <name>.svg next to this file becomes <name>.png at <scale> times its size (2 gives 1920 x 1080 for the
960 x 540 figures). With --fonts, every .woff2 file in that folder is offered to the page under the family name
taken from its file name ("SpaceGrotesk-latin.woff2" -> "Space Grotesk", "SpaceMono-700-latin.woff2" -> "Space Mono",
weight 700), so a figure can be rendered in a typeface that is not installed. Fonts are not kept in the repository.
The browser is found in the usual install folders, or taken from the environment variable FIGURE_BROWSER.
"""
import argparse
import base64
import os
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/chromium", "/usr/bin/google-chrome"]


def font_css(folder):
    out = []
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".woff2"):
            continue
        stem = fn[:-6].split("-")
        family = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem[0])
        weight = next((p for p in stem[1:] if p.isdigit()), None)
        data = base64.b64encode(open(os.path.join(folder, fn), "rb").read()).decode("ascii")
        out.append("@font-face{font-family:'%s';font-weight:%s;src:url(data:font/woff2;base64,%s) format('woff2')}"
                   % (family, weight or "300 700", data))
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--fonts", default="")
    a = ap.parse_args()
    exe = os.environ.get("FIGURE_BROWSER") or next((b for b in BROWSERS if os.path.exists(b)), None)
    if not exe:
        raise SystemExit("no Edge or Chrome found; set FIGURE_BROWSER")
    fonts = font_css(a.fonts) if a.fonts else ""
    for name in a.names:
        svg = open(os.path.join(HERE, name + ".svg"), encoding="utf-8").read()
        w, h = (int(v) for v in re.search(r'width="(\d+)" height="(\d+)"', svg).groups())
        bg = re.search(r'<rect width="100%" height="100%" fill="([^"]+)"', svg)
        page = ("<!doctype html><meta charset='utf-8'><style>%s html,body{margin:0;background:%s}svg{display:block}</style>%s"
                % (fonts, bg.group(1) if bg else "#ffffff", svg))
        with tempfile.TemporaryDirectory() as tmp:
            html = os.path.join(tmp, name + ".html")
            open(html, "w", encoding="utf-8").write(page)
            out = os.path.join(HERE, name + ".png")
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=%g" % a.scale,
                            "--window-size=%d,%d" % (w, h), "--virtual-time-budget=4000", "--screenshot=" + out,
                            "file:///" + html.replace("\\", "/")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            print(name + ".png", os.path.getsize(out) if os.path.exists(out) else "NOT WRITTEN")


if __name__ == "__main__":
    main()
