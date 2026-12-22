"""Build the final presentation as one HTML file that opens offline (double-click, no server).

    venv\\Scripts\\python.exe slides\\final\\build.py

- deck.src.html is the source. The data figures (FIG markers) come from poster/tools/make_figures.py,
  which reads the 7 Dec 2026 logs (field-test-20261207/) and instance/signal_survey.jsonl, so the
  deck and the A0 poster always show the same numbers.
- three.js (vendor/three.module.min.js, MIT) and the fonts (assets/fonts, SIL OFL) are packed into
  the page: Chrome does not load module files or fetch() from a page opened from disk.
- The phone screens stay in assets/ next to the output (images load fine from disk).
Output: slides/final/SmartCheck_Final.html
"""
import base64
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

spec = importlib.util.spec_from_file_location("make_figures", ROOT / "poster" / "tools" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

FONTS = [("Prompt", 700, "prompt-latin-700-normal.woff2"), ("Prompt", 800, "prompt-latin-800-normal.woff2"),
         ("IBM Plex Sans", 400, "IBMPlexSans-Regular.woff2"), ("IBM Plex Sans", 600, "IBMPlexSans-SemiBold.woff2"),
         ("IBM Plex Sans", 700, "IBMPlexSans-Bold.woff2")]


def main():
    html = (HERE / "deck.src.html").read_text(encoding="utf-8")
    figs = mf.figures(verbose=False)
    for name in ("stages", "rssi", "face", "plan"):
        html = mf.write_fig(html, name, figs[name])
    survey = {k: (int(v) if v == int(v) else v) for k, v in figs["survey"].items()}
    html = html.replace("/*DATA:survey*/{}/*END*/", json.dumps(survey))

    faces = []
    for family, weight, name in FONTS:
        data = base64.b64encode((HERE / "assets" / "fonts" / name).read_bytes()).decode()
        faces.append(f"@font-face {{ font-family: '{family}'; font-weight: {weight}; font-display: block; "
                     f"src: url(data:font/woff2;base64,{data}) format('woff2'); }}")
    html = html.replace("/*FONTS*/", "\n  ".join(faces))

    three = (HERE / "vendor" / "three.module.min.js").read_text(encoding="utf-8")
    assert "</script" not in three.lower(), "three.js text would close the script tag"
    offline = html.replace("<!--THREE-->", '<script type="text/plain" id="three-src">' + three + "</script>")

    out = HERE / "SmartCheck_Final.html"
    out.write_text(offline, encoding="utf-8")
    print("survey", survey)
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")
    build_web(html)


BLOB_IMPORT = ("await import(URL.createObjectURL(new Blob([document.getElementById('three-src').textContent], "
               "{ type: 'text/javascript' })))")
WEB_NAV = """<style>
  #webnav { position: fixed; right: 16px; bottom: 16px; display: flex; gap: 8px; z-index: 50; }
  #webnav button { width: 48px; height: 48px; border-radius: 24px; border: 1px solid #c9d3e6; background: #fff;
    color: #0f2a5c; font: 700 22px/1 system-ui, sans-serif; cursor: pointer; box-shadow: 0 2px 8px rgba(15,42,92,.15); }
  #webnav button:focus-visible { outline: 3px solid #2d5bd0; outline-offset: 2px; }
</style>
<div id="webnav"><button id="navPrev" aria-label="Previous">&#8592;</button><button id="navNext" aria-label="Next">&#8594;</button></div>
<script>
{ const key = k => dispatchEvent(new KeyboardEvent('keydown', { key: k }));
  document.getElementById('navPrev').addEventListener('click', () => key('ArrowLeft'));
  document.getElementById('navNext').addEventListener('click', () => key('ArrowRight')); }
</script>
</body>"""


def build_web(html):
    """Copy for the claude.ai share link: that page may not import blob: scripts, so three.js is its own file."""
    import shutil
    web = HERE / "web"
    (web / "assets").mkdir(parents=True, exist_ok=True)
    assert BLOB_IMPORT in html, "three.js import line changed; update BLOB_IMPORT"
    page = html.replace("<!--THREE-->", "").replace(BLOB_IMPORT, "await import('./three.module.min.js')")
    if 'name="claude:search"' not in page:
        page = page.replace("</title>", '</title>\n<meta name="claude:search" content="A 16-slide presentation of the '
                            'SmartCheck classroom attendance system final test: results tables, timing charts, a signal '
                            'survey and an interactive 3D model of the test room with camera stops. Use the arrow keys '
                            'or the on-screen buttons to move through it.">', 1)
    page = page.replace("</body>", WEB_NAV, 1)
    (web / "index.html").write_text(page, encoding="utf-8")
    shutil.copy2(HERE / "vendor" / "three.module.min.js", web / "three.module.min.js")
    for img in (HERE / "assets").glob("*.png"):
        shutil.copy2(img, web / "assets" / img.name)
    print("wrote", web / "index.html")


if __name__ == "__main__":
    main()
