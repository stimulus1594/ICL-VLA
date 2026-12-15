"""Build the retrieval report: figures, numbers.json, REPORT.md and REPORT_inline.md (base64 images).

  cd reports/ici_retrieval_20261209 && mkdir -p tmp && CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=tmp TMPDIR=tmp PYTHONPATH=src $ZW/conda_envs/openpi/bin/python src/make.py && rm -rf tmp
"""

from __future__ import annotations

import base64
import os
import re
import sys

import figs as F
import stats
from common import N, ROOT, rel

FILM_EXAMPLE = ("libero_spatial", 6, 40)  # TS1, init state 40 (the trial with a video)


def build_figures() -> dict:
    out = {"film_example": FILM_EXAMPLE}
    out["fig_success"] = F.fig_success()
    out["train_ex"] = F.train_example()
    out["fig_train"] = F.fig_train_sample(out["train_ex"])
    out["fig_recall"], _ = F.fig_recall()
    out["mining_ex"] = F.mining_example()
    out["fig_mining"] = F.fig_mining(out["mining_ex"])
    out["fig_train_stats"], _ = F.fig_train_stats()
    out["fig_lag"] = F.fig_lag()
    out["fig_staircase"] = F.fig_staircase(FILM_EXAMPLE)
    out["fig_film"], out["film_info"] = F.fig_filmstrip(FILM_EXAMPLE)
    out["switch_example"] = F.pick_switch_example()
    out["fig_switch"], out["switch_info"] = F.fig_switch(out["switch_example"])
    out["fig_close"], _ = F.fig_close()
    return out


def inline_images(md: str) -> str:
    def repl(m):
        alt, path = m.group(1), m.group(2)
        p = os.path.join(ROOT, path)
        ext = os.path.splitext(p)[1].lower().lstrip(".")
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}[ext]
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        return f"![{alt}](data:{mime};base64,{b64})"

    return re.sub(r"!\[([^\]]*)\]\((figures/[^)]+)\)", repl, md)


def main():
    import report_text as T

    fig = build_figures()
    S = stats.compute(fig)
    fig["fig_conf"] = F.fig_conf(0.65, S["thr_rule"])
    md = T.build(fig, S)
    with open(os.path.join(ROOT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(ROOT, "REPORT_inline.md"), "w", encoding="utf-8") as f:
        f.write(inline_images(md))
    N.dump(os.path.join(ROOT, "numbers.json"))
    print("wrote", rel(os.path.join(ROOT, "REPORT.md")), len(md), "chars,", len(N.d), "numbers")
    used = set(re.findall(r"\]\((figures/[^)]+)\)", md))
    on_disk = {"figures/" + x for x in os.listdir(os.path.join(ROOT, "figures"))}
    print("figures not referenced:", sorted(on_disk - used) or "none", "| missing:", sorted(used - on_disk) or "none")
    check_trace(md)


def check_trace(md: str):
    """Every decimal number in the report must equal (after rounding) a registered value or 100 x one."""
    vals = set()
    raw = []

    def add(x):
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            raw.append(float(x))
            for d in range(5):
                vals.add(round(float(x), d))
                vals.add(round(float(x) * 100, d))

    for e in N.d.values():
        v = e.get("value")
        add(v)
        if isinstance(v, (list, tuple)):
            for vv in v:
                add(vv)
    text = "\n".join(l for l in md.splitlines() if not l.startswith("#"))  # headings
    text = re.sub(r"第 \d+(\.\d+)*([、–]\d+(\.\d+)*)* 节", "", text)  # section references
    text = re.sub(r"§\d+(\.\d+)*", "", text)
    text = re.sub(r"arXiv:\d+\.\d+", "", text)
    text = re.sub(r"Qwen\d+(\.\d+)?-VL[-\w]*", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    missing = []
    for m_ in re.finditer(r"(?<![\w.\-])([-+−]?)(\d+\.\d+)(e[-+]\d+)?(%?)", text):
        sign, num, exp, pc = m_.groups()
        x = float(num + (exp or "")) * (-1 if sign in ("-", "−") else 1)
        if exp:  # scientific notation: compare with 2 significant digits
            ok = any(v != 0 and abs(v - x) <= 0.051 * abs(x) for v in raw)
        else:
            nd = len(num.split(".")[1])
            ok = round(x, nd) in vals or round(abs(x), nd) in vals
        if not ok:
            missing.append(m_.group(0))
    print("trace check: decimals not found in numbers.json:", sorted(set(missing)) or "none")


if __name__ == "__main__":
    sys.exit(main())
