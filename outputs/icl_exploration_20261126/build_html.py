"""icl-exploration.md -> icl-exploration.html: one self-contained page (figures embedded as base64, table of contents).

Supports the Markdown used in the write-up: headings, paragraphs, nested "-" and "1." lists, tables, images on their own
line (the following *italic* line becomes the caption), fenced code, "---" rules, `code`, **bold**, *italic*, links.

  python build_html.py
"""

from __future__ import annotations

import base64
import html
import pathlib
import re

OUT = pathlib.Path(__file__).resolve().parent
SRC, DST = OUT / "icl-exploration.md", OUT / "icl-exploration.html"


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])", r"<i>\1</i>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def image(src: str, alt: str, caption: str | None) -> str:
    data = base64.b64encode((OUT / src).read_bytes()).decode()
    cap = f"<figcaption>{inline(caption)}</figcaption>" if caption else ""
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">{cap}</figure>'


def convert(md: str) -> tuple[str, list[tuple[str, str]]]:
    lines, out, toc, i = md.splitlines(), [], [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1 : j])) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,4}) (.*)", line)
        if m:
            n, text = len(m.group(1)), m.group(2)
            anchor = f"s{len(toc)}"
            if n == 2:
                toc.append((anchor, text))
            out.append(f'<h{n} id="{anchor}">{inline(text)}</h{n}>')
            i += 1
            continue
        if line.strip() == "---":
            out.append("<hr>")
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", line)
        if m:
            cap = None
            k = i + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines) and re.match(r"^\*[^*].*\*\s*$", lines[k]):
                cap, i = lines[k].strip()[1:-1], k
            out.append(image(m.group(2), m.group(1), cap))
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not set("".join(cells)) <= set("-: "):
                    rows.append(cells)
                i += 1
            head, body = rows[0], rows[1:]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>")
            continue
        if re.match(r"^\s*(-|\d+\.) ", line):
            stack = []  # (indent, tag)
            while i < len(lines) and (re.match(r"^\s*(-|\d+\.) ", lines[i]) or (lines[i].startswith("  ") and lines[i].strip())):
                m = re.match(r"^(\s*)(-|\d+\.) (.*)", lines[i])
                if not m:  # continuation line of the previous item
                    out[-1] = out[-1][: -len("</li>")] + " " + inline(lines[i].strip()) + "</li>"
                    i += 1
                    continue
                ind, tag = len(m.group(1)), "ol" if m.group(2)[0].isdigit() else "ul"
                while stack and stack[-1][0] > ind:
                    _, t, nested = stack.pop()
                    out.append(f"</{t}>" + ("</li>" if nested else ""))
                if not stack or stack[-1][0] < ind:
                    if stack and out[-1].endswith("</li>"):
                        out[-1] = out[-1][: -len("</li>")]
                        stack.append((ind, tag, True))
                    else:
                        stack.append((ind, tag, False))
                    out.append(f"<{tag}>")
                out.append(f"<li>{inline(m.group(3))}</li>")
                i += 1
            while stack:
                ind, tag, nested = stack.pop()
                out.append(f"</{tag}>" + ("</li>" if nested else ""))
            continue
        if line.strip():
            para = [line.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|```|---|\s*(-|\d+\.) )", lines[i]):
                para.append(lines[i].strip())
                i += 1
            out.append(f"<p>{inline(' '.join(para))}</p>")
            continue
        i += 1
    return "\n".join(out), toc


CSS = """
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;margin:0;color:#1f2d3d;line-height:1.7;background:#fafbfc}
main{max-width:1180px;margin:0 auto;padding:28px 40px 80px;background:white;box-shadow:0 0 18px rgba(0,0,0,.06)}
nav{position:fixed;left:12px;top:24px;width:210px;font-size:13px;line-height:1.5}
nav a{display:block;color:#566573;text-decoration:none;padding:3px 6px;border-left:3px solid transparent}
nav a:hover{border-left-color:#2e86de;color:#1b4f72}
@media (max-width:1650px){nav{display:none}}
h1{font-size:28px;border-bottom:3px solid #2e86de;padding-bottom:10px}
h2{font-size:22px;margin-top:42px;color:#1b4f72}
h3{font-size:18px;margin-top:28px;color:#21618c}
figure{margin:18px 0 26px;text-align:center}
figure img{max-width:100%;border:1px solid #e5e8e8;border-radius:6px}
figcaption{font-size:14px;color:#566573;margin-top:6px;text-align:left;padding:0 6px}
table{border-collapse:collapse;margin:12px 0 18px;font-size:14px;width:100%}
th,td{border:1px solid #d5dbdb;padding:6px 10px;vertical-align:top}
th{background:#eaf2f8}
tr:nth-child(even) td{background:#fbfcfc}
code{background:#f2f4f4;padding:1px 5px;border-radius:3px;font-size:90%}
pre{background:#f4f6f7;padding:12px 16px;border-radius:6px;overflow-x:auto}
pre code{background:none;padding:0}
hr{border:none;border-top:1px solid #e5e8e8;margin:34px 0}
li{margin:3px 0}
"""


def main():
    body, toc = convert(SRC.read_text())
    nav = "".join(f'<a href="#{a}">{inline(t)}</a>' for a, t in toc)
    title = re.search(r"^# (.*)", SRC.read_text(), re.M).group(1)
    DST.write_text(f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                   f"<style>{CSS}</style></head><body><nav>{nav}</nav><main>{body}</main></body></html>")
    print(f"wrote {DST} ({DST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
