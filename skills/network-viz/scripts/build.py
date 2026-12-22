#!/usr/bin/env python3
"""Build the network page as one HTML file that works offline.

    python3 build.py [output.html]     default: visualizations/neural-sde.html in this repo
"""
import base64
import json
import re
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else SKILL.parent.parent / "visualizations" / "neural-sde.html"
VENDOR, APP = SKILL / "vendor", SKILL / "app"


def data_uri(path):
    return "data:font/woff2;base64," + base64.b64encode(path.read_bytes()).decode()


# KaTeX lists woff2, woff and ttf for each font. Keep and embed the first.
katex_css = re.sub(r'src:url\(fonts/([\w-]+)\.woff2\)[^;}]*',
                   lambda m: f'src:url({data_uri(VENDOR / "fonts" / (m[1] + ".woff2"))}) format("woff2")',
                   (VENDOR / "katex.min.css").read_text())
font = f'@font-face{{font-family:"Schibsted Grotesk Variable";font-weight:400 900;src:url({data_uri(VENDOR / "fonts" / "schibsted-grotesk.woff2")}) format("woff2")}}'
scripts = [(VENDOR / n).read_text() for n in ("gsap.min.js", "katex.min.js")] + [(APP / n).read_text() for n in ("model.js", "scene.js", "single.js", "joint.js", "details.js", "main.js")]


def compact(path):
    return json.dumps(json.loads(path.read_text()), ensure_ascii=False, separators=(",", ":"))


parts = {
    "STYLE": font + katex_css + (APP / "style.css").read_text(),
    "CONTENT": compact(SKILL / "components.json"),
    "MODELS": compact(SKILL / "data" / "models.json"),
    "SCRIPTS": "\n;\n".join(scripts),
}
html = (APP / "template.html").read_text()
for name, value in parts.items():
    if name != "STYLE":
        value = value.replace("</script", "<\\/script")
    html = html.replace("/*{{" + name + "}}*/", value)
if "{{" + "STYLE" in html or "url(fonts/" in html:
    sys.exit("build failed: something was not embedded")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html)
print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
