"""Export an executed notebook to a standalone HTML report (code folded, figures inline).

Usage: python3 export_html.py <notebook.ipynb> <out.html>
Exists because nbconvert is broken in this environment (missing `bleach`).
"""
import html
import sys

import markdown
import nbformat

CSS = """
:root { --bg:#fcfcfb; --fg:#1d1d1b; --muted:#6b6a65; --rule:#e1e0d9; --code:#f3f2ee; --accent:#2a78d6; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#1a1a19; --fg:#f0efec; --muted:#a3a29b; --rule:#2c2c2a; --code:#242422; --accent:#3987e5; color-scheme:dark; } }
:root[data-theme="dark"] { --bg:#1a1a19; --fg:#f0efec; --muted:#a3a29b; --rule:#2c2c2a; --code:#242422; --accent:#3987e5; color-scheme:dark; }
body { background:var(--bg); color:var(--fg); margin:0;
  font:15px/1.65 -apple-system, "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", system-ui, sans-serif; }
main { max-width:1180px; margin:0 auto; padding-block:32px 80px;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size:1.9rem; line-height:1.25; text-wrap:balance; margin:0 0 .6em; }
h2 { font-size:1.35rem; margin:2.2em 0 .5em; padding-top:.8em; border-top:1px solid var(--rule); }
h3 { font-size:1.08rem; margin:1.6em 0 .4em; }
.md p, .md li { max-width:72ch; }
code { background:var(--code); padding:.1em .35em; border-radius:4px; font-size:.9em; }
details { margin:.6em 0; }
summary { cursor:pointer; color:var(--muted); font-size:.85rem; }
pre { background:var(--code); padding:12px 14px; border-radius:6px; overflow-x:auto; font-size:12.5px; line-height:1.5; }
pre.out { background:transparent; border-left:3px solid var(--rule); border-radius:0; color:var(--fg); }
.fig { overflow-x:auto; margin:10px 0 18px; }
.fig img { max-width:100%; height:auto; background:#fcfcfb; border-radius:4px; }
a { color:var(--accent); }
"""


def main(src, dst):
    nb = nbformat.read(src, 4)
    # page title = first level-1 markdown heading, falling back to the file name
    title = next((ln[2:].strip() for c in nb.cells if c.cell_type == "markdown"
                  for ln in c.source.splitlines() if ln.startswith("# ")), src)
    title = html.escape(title)
    parts = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            parts.append(f'<div class="md">{markdown.markdown(cell.source, extensions=["tables", "fenced_code"])}</div>')
            continue
        parts.append(f"<details><summary>Code</summary><pre><code>{html.escape(cell.source)}</code></pre></details>")
        for o in cell.get("outputs", []):
            if o.output_type == "stream" and o.name == "stdout":
                parts.append(f'<pre class="out">{html.escape(o.text.rstrip())}</pre>')
            elif "data" in o and "image/png" in o["data"]:
                parts.append(f'<div class="fig"><img alt="figure" src="data:image/png;base64,{o["data"]["image/png"].strip()}"></div>')
            elif "data" in o and "text/plain" in o["data"] and o.output_type == "execute_result":
                parts.append(f'<pre class="out">{html.escape(o["data"]["text/plain"])}</pre>')
            elif o.output_type == "error":
                parts.append(f'<pre class="out">{html.escape(o.ename + ": " + o.evalue)}</pre>')
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>{title}</title><style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(doc)


if __name__ == "__main__":
    main(*sys.argv[1:3])
