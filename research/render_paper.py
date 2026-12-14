import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
import mistune


ROOT = Path(__file__).resolve().parent


def equation(source):
    output = BytesIO()
    expression = " ".join(source.split())
    math_to_image(f"${expression}$", output, prop=FontProperties(size=11), format="svg")
    image = base64.b64encode(output.getvalue()).decode("ascii")
    return f'<img class="math" alt="{escape(source, quote=True)}" src="data:image/svg+xml;base64,{image}">'


class Renderer(mistune.HTMLRenderer):
    def link(self, text, url, title=None):
        return super().link(text, url, title) if url.startswith("https://") else text

    def inline_math(self, text):
        return equation(text)

    def block_math(self, text):
        unaligned = text.replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "").replace("&", "")
        lines = unaligned.split(r"\\")
        return '<div class="display">' + "".join(equation(line) for line in lines if line.strip()) + "</div>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render = mistune.create_markdown(renderer=Renderer(), plugins=["math", "table"])
    body = render((ROOT / "paper.md").read_text(encoding="utf-8-sig"))
    args.output.write_text(
        f"""<!doctype html>
        <html lang="en"><head><meta charset="utf-8">
        <title>mixture of elastic loops</title><base href="{ROOT.as_uri()}/">
        <style>
        @page {{ size: A4; margin: 17mm 19mm; }}
        body {{ color: #182e36; font: 10.5pt/1.48 Georgia, serif; }}
        h1,h2,h3 {{ font-family: Arial, sans-serif; line-height: 1.18; break-after: avoid; }}
        h1 {{ font-size: 26pt; margin: 0 0 6pt; }}
        h2 {{ font-size: 14pt; margin: 0 0 10pt; }}
        h3 {{ font-size: 12pt; margin: 13pt 0 4pt; }}
        p {{ margin: 5pt 0 8pt; orphans: 3; widows: 3; }}
        a {{ color: #087971; text-decoration: none; }}
        table {{ border-collapse: collapse; width: 100%; break-inside: avoid; margin: 7pt 0; font-size: 9pt; }}
        th,td {{ border-bottom: 1px solid #cfdbd7; padding: 3pt 4pt; }}
        img {{ max-width: 100%; break-inside: avoid; }}
        .math {{ vertical-align: middle; }}
        .display {{ text-align: center; break-inside: avoid; margin: 7pt 0; }}
        .display .math {{ display: block; margin: 5pt auto; }}
        </style></head><body>{body}</body></html>""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
