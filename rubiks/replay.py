"""Bundle the replay viewer (viewer/) and a solve file into one HTML file
that opens straight from disk and works offline."""

from __future__ import annotations

import json
import re
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "viewer"


def _js_literal(obj) -> str:
    # Keep "</script>" and friends from ending the inline script early.
    return json.dumps(obj, indent=1).replace("</", "<\\/")


def build_html(solve: dict, name: str) -> str:
    html = (VIEWER / "index.html").read_text()

    def inline_script(match: re.Match) -> str:
        src = match.group(1)
        if src == "sample-solve.js":
            body = (
                f"window.EMBEDDED_SOLVE = {_js_literal(solve)};\n"
                f"window.EMBEDDED_SOLVE_NAME = {_js_literal(name)};"
            )
        else:
            body = (VIEWER / src).read_text()
        return "<script>\n" + body.replace("</script", "<\\/script") + "\n</script>"

    html = re.sub(r'<script src="([^"]+)"></script>', inline_script, html)
    css = (VIEWER / "style.css").read_text()
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}</style>")
    return html
