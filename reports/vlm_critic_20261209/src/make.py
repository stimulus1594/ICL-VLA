"""Build the VLM-critic report: figures, numbers.json, REPORT.md and REPORT_inline.md (base64 images).

  cd reports/vlm_critic_20261209 && mkdir -p tmp && CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp \
    TMPDIR=tmp PYTHONPATH=src $ZW/conda_envs/openpi/bin/python src/make.py && rm -rf tmp
"""

from __future__ import annotations

import base64
import os
import re
import sys

import data as D
import figs as F
from common import N, ROOT, rel


def pick_examples() -> dict:
    """Fixed rules (no looking at scores):
    curves / done examples: in the rollout test_unseen sub subset, O1, in file order: the first success, the first ordinary
      failure, the first wrong-object failure (the same rule as the merged report);
    sub examples: in that success episode, the first query of step k=0 with label 1 and the last query of the last step
      with label 0;
    wrong-object gallery: per held-out task, the first wrong-object failure in the rollout test_unseen done file."""
    eps = D.episodes()
    seen, order = set(), []
    for q in D.queries("rollout_test_unseen_sub"):
        if q["held"] == "O1" and q["episode"] not in seen:
            seen.add(q["episode"])
            order.append(q["episode"])
    succ = next(e for e in order if eps[e]["success"])
    fail = next(e for e in order if not eps[e]["success"] and not eps[e]["wrong_object"])
    wrong = next(e for e in order if eps[e]["wrong_object"])
    sq = [q for q in D.queries("rollout_test_unseen_sub") if q["episode"] == succ]
    kmax = max(q["k"] for q in sq)
    sub1 = next(q for q in sq if q["k"] == 0 and q["label"] == 1)
    sub2 = [q for q in sq if q["k"] == kmax and q["label"] == 0][-1]
    gallery = {}
    for q in D.queries("rollout_test_unseen_done"):
        if q.get("is_last") and q["held"] not in gallery and eps[q["episode"]]["wrong_object"]:
            gallery[q["held"]] = q["episode"]
    return {"succ": succ, "fail": fail, "wrong": wrong, "sub": [sub1, sub2],
            "gallery": [(h, gallery[h]) for h in D.HELD]}


def other_in_goal(eid: str) -> list[str]:
    t = D.layout_trial(eid)
    target = t["target"]
    return [o for o, g in t["goal_predicates"].items() if g.get("at_end") and o != target]


def ep_title(eid: str) -> str:
    e = D.episodes()[eid]
    res = "成功" if e["success"] else ("失败（别的物体在目标区域）" if e["wrong_object"] else "失败")
    return f"{e['held']} {res}\n{e['model']} 第 {e['step']} 步，初始状态 {e['init_state']}"


def build_figures() -> dict:
    out = {}
    ex = pick_examples()
    out["ex"] = ex
    out["fig_sources"] = F.fig_sources()
    last = D.last_done()
    out["done_rows"] = [(ep_title(ex["succ"]), last[ex["succ"]]), (ep_title(ex["wrong"]), last[ex["wrong"]])]
    out["fig_done"] = F.fig_done_queries(out["done_rows"])
    sub_rows = []
    for q in ex["sub"]:
        sub_rows.append((f"第 {q['k'] + 1} 步：{q['subtask_text']}\nt = {q['t']}，标签 {q['label']}", q))
    out["sub_rows"] = sub_rows
    out["fig_sub"] = F.fig_sub_queries(sub_rows)
    out["fig_auc"] = F.fig_auc_main()
    out["fig_source"] = F.fig_source()
    out["fig_task"] = F.fig_per_task()
    out["roc_methods"] = ["critic@head", "siglip_cos", "zs_qwen35_9b", "zs_robometer", "sft_x", "sft_s", "rl_sft"]
    out["fig_roc"], out["roc_auc"] = F.fig_roc(out["roc_methods"])
    out["fig_wrong"] = F.fig_wrong_scatter()
    g_rows = []
    for h, eid in ex["gallery"]:
        oth = other_in_goal(eid)
        e = D.episodes()[eid]
        names = "、".join(D.OBJ_ZH.get(o, o) for o in oth) if oth else "?"
        g_rows.append((f"{h}：目标区域里是{names}\n（{e['model']} 第 {e['step']} 步，初始状态 {e['init_state']}）", eid))
    out["gallery_rows"] = g_rows
    out["fig_gallery"] = F.fig_wrong_examples(g_rows)
    out["fig_rl"], out["rl_chosen"] = F.fig_rl()
    c_rows = [(ep_title(ex["succ"]).replace("\n", "，"), ex["succ"]),
              (ep_title(ex["fail"]).replace("\n", "，"), ex["fail"]),
              (ep_title(ex["wrong"]).replace("\n", "，"), ex["wrong"])]
    out["curve_rows"] = c_rows
    out["fig_curves"] = F.fig_curves(c_rows)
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
    md = T.build(fig)
    with open(os.path.join(ROOT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(ROOT, "REPORT_inline.md"), "w", encoding="utf-8") as f:
        f.write(inline_images(md))
    N.dump(os.path.join(ROOT, "numbers.json"))
    print("wrote", rel(os.path.join(ROOT, "REPORT.md")), len(md), "chars,", len(N.d), "numbers")
    check_trace(md)


def check_trace(md: str):
    """Every decimal number in the report must equal (after rounding) a registered value, CI end or 100 x one."""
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
        if isinstance(v, dict):
            for vv in v.values():
                add(vv)
        for c in e.get("ci95") or []:
            add(c)
    text = "\n".join(l for l in md.splitlines() if not l.startswith("#"))  # headings
    text = re.sub(r"第 \d+(\.\d+)+(–\d+(\.\d+)+)? 节", "", text)  # section references
    text = re.sub(r"arXiv:\d+\.\d+", "", text)
    text = re.sub(r"TRL \d+\.\d+|vLLM \d+\.\d+\.\d+|vllm \d+\.\d+\.\d+", "", text)  # versions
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
