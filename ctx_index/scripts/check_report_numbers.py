"""Section 7's check of the report: every number in REPORT.md can be found in numbers.json (or is a protocol constant of
GOAL.md, listed below with its section), and the G22 table's success counts recounted straight from the result files.

  python $CI/scripts/check_report_numbers.py   # -> outputs/report/numbers_check.json; exit 1 on a number not found

Numbers are compared as text in the formats the report uses (integers; floats with 0-3 decimals or 2 significant
digits; rates also x100), ignoring the sign. Skipped: inline code (paths, names), image links, and names that contain
digits (S1, TO2, G22, v9, DINOv2, ...).
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys

CI = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ctx_index")
OUT = CI / "outputs" / "report"
NUM = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?")
# protocol / design constants (GOAL.md), not results
CONSTANTS = {
    "0": "t = 0 of the index figure (section 7); 0-49 init states (5.1)", "40": "t of the index figure (section 7)",
    "80": "t of the index figure (section 7)", "120": "t of the index figure (section 7)",
    "49": "init states 0-49 (5.1)", "50": "50 trials per cell (5.1)", "7": "seed 7 (5.1)", "5": "replan 5 (5.1); 5 cm; 5 pp (6)",
    "10": "10 cm (5.2); 10 pp (6); VICTR's 10 demonstrations (1.2)", "8": "8 frames, +-8 jitter (3.1, 3.2)",
    "128": "128 steps / demonstration tokens (3.1)", "12": "GL's 12 frames (3.1)", "192": "GL's 192 steps (3.1)",
    "200": "held-out trials per metric (1.3)", "100": "swap / training trials (1.3)", "400": "pooled pairs (6)",
    "0.05": "p threshold (6)", "0.01": "p threshold (6)", "95": "95% intervals (6)", "4": "4 held-out tasks (0)",
    "3": "3 processes per GPU (5.1); ICI-VLA's 3 segments (1.2); 3 smoke trials (M1)", "25": "ICI-VLA's 25-step segments (1.2)",
    "14": "ICI-VLA's ~140k library (1.2)", "1": "1 demonstration / 1 block (1.2, 3); 1 process per GPU",
    "2": "2 seeds / 2 models", "42": "seed 42 (4.1)", "43": "seed 43 (4.1)", "30": "30 h cut (4.3)",
    "19999": "last checkpoint (4.1)", "1000": "warmup / step window (4.1)", "10000": "kept checkpoint (4.1)",
    "300": "smoke steps (M1)", "500": "loss smoothing window of the figure", "6": "2 models x 3 signals",
    "1.0": "state rule weight (3.3)",
}
SKIP = [
    re.compile(r"`[^`]*`"),                                 # inline code
    re.compile(r"!\[[^\]]*\]\([^)]*\)"),                    # images
    re.compile(r"\b(?:TO|S|O|G|M|B|Q|R|D|H|L)\d+\b"),       # task / gate / milestone / paper names
    re.compile(r"\bv9\b|DINOv2|ViT-B/14|Gemma 3|Qwen3|π0\.5|π0|libero4|layout_m1|ci_m1|arXiv:\S+"),
    re.compile(r"问题 \d|第 [\d.]+ 节|第 \d+ 轮|^#+ [\d.]+", re.M),
    re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"),      # the generation time (numbers.json time_utc)
]


def available(N) -> set[str]:
    out: set[str] = set()

    def add(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, int):
            out.update({str(v), str(abs(v))})
            return
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                return
            for x in (abs(v), 100 * abs(v)):
                for f in ("{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:.4f}", "{:.2g}"):
                    out.add(f.format(x))
                if float(x).is_integer():
                    out.add(str(int(x)))
            out.add(repr(abs(v)))
            return
        if isinstance(v, str):
            out.update(NUM.findall(v))

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                add(str(k))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        else:
            add(o)

    walk(N)
    return out


def g22_recount(md: str, N) -> dict:
    """Recount every G22 table cell (k/n) from the result files listed in numbers.json (raw trials' success)."""
    rows = {}
    sec = md.split("## 3. G22 总表", 1)[1].split("按任务", 1)[0]
    header = None
    for line in sec.splitlines():
        if line.startswith("| 模型 |"):
            header = [c.strip() for c in line.strip("|").split("|")]
        elif line.startswith("| ") and header and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[0]] = dict(zip(header, cells))
    label_to_model = {}
    import importlib

    sys.path.insert(0, str(CI / "scripts"))
    R = importlib.import_module("make_report")
    if N.get("best"):
        b = N["best"]
        R.LABEL.update({f"ci_{b}_s43": f"{b.upper()} 种子 43", f"ci_v9_{b}": f"v9 + {b.upper()}", f"ci_{b}": b.upper()})
    for m in N["tables"]:
        label_to_model[R.LABEL.get(m, m)] = m
    checked, bad = 0, []
    order = {R.MNAME[m]: f"{m[0]}|{m[1]}" for m in R.TABLE_ORDER}
    for lab, row in rows.items():
        m = label_to_model.get(lab)
        if m is None:
            bad.append({"row": lab, "problem": "label not found"})
            continue
        for col, key in order.items():
            cell = row.get(col, "—")
            t = N["tables"][m].get(key)
            if cell == "—" or t is None:
                if (cell == "—") != (t is None):
                    bad.append({"row": lab, "metric": key, "problem": "missing on one side"})
                continue
            k, n = (int(x) for x in cell.split(" ")[0].split("/"))
            succ, trials = 0, 0
            for f in t["files"]:
                p = pathlib.Path(f.replace("$CI", str(CI)).replace("$LT", str(CI.parent / "layout_test"))
                                 .replace("$RL", str(CI.parent / "relayout")))
                r = json.loads(p.read_text())
                succ += sum(bool(x["success"]) for x in r["trials"])
                trials += len(r["trials"])
            checked += 1
            if (k, n) != (succ, trials):
                bad.append({"row": lab, "metric": key, "report": [k, n], "files": [succ, trials]})
    return {"cells_checked": checked, "rows": len(rows), "mismatches": bad}


def main():
    md = (OUT / "REPORT.md").read_text()
    N = json.loads((OUT / "numbers.json").read_text())
    avail = available(N)
    text = md
    for rx in SKIP:
        text = rx.sub(" ", text)
    found, missing, const = 0, [], {}
    for m in NUM.finditer(text):
        tok = m.group(0)
        if tok in avail:
            found += 1
        elif tok in CONSTANTS:
            const[tok] = CONSTANTS[tok]
        else:
            ctx = text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")
            missing.append({"number": tok, "context": ctx})
    g22 = g22_recount(md, N)
    res = {"numbers_found_in_numbers_json": found, "protocol_constants": const, "not_found": missing, "g22_recount": g22,
           "ok": not missing and not g22["mismatches"]}
    (OUT / "numbers_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "protocol_constants"}, indent=1, ensure_ascii=False)[:6000])
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
