"""Shared statistics and result loading for the pi0_check reports (GOAL.md 6, 7; pi0_check C: GOAL_C.md 4, whose rules
are those of GOAL.md 6): Wilson intervals, the exact two-sided McNemar test on (task, init state) pairs, the verdict
rules, the paper's numbers (read from contextflow_pi05/GOAL.md line 49), and per-trial records of a cell (task_XX.json +
task_XX.layout.json). Copied from pi0_check/B/scripts/pcstats.py (f091566); C only adds the PCC path (B's and A's result
files are only read).
"""

from __future__ import annotations

import json
import math
import pathlib
import re

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
PB = ZW / "pi0_check" / "B"  # read only
PCC = ZW / "pi0_check" / "C"
PA = ZW / "pi0_check" / "A"
CF = ZW / "contextflow_pi05"
RL = ZW / "relayout"
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
TARGET = {"O1": "milk_1", "O2": "tomato_sauce_1"}
BUTTER_OBJ = "butter_1"
BASKET = "basket_1"
NO_CLOSE = "(no close)"
GATE = 140  # GOAL.md 6: TS1 + TS2 + TO1 + TO2 >= 140/200
PAPER_SOURCE = (CF / "GOAL.md", 49)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval of k/n (as fractions)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b, c discordant pairs (binomial test of b against Bin(b + c, 1/2))."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def verdict(diff: int, p: float) -> str:
    """GOAL.md 6: higher / lower if |diff| >= 20 and p < 0.01; no clear difference if |diff| < 10 and p >= 0.05."""
    if diff >= 20 and p < 0.01:
        return "高于"
    if diff <= -20 and p < 0.01:
        return "低于"
    if abs(diff) < 10 and p >= 0.05:
        return "没有明显差别"
    return "不确定"


def paper() -> dict:
    """The paper's pi0 (instruction only, trained on the training tasks) from contextflow_pi05/GOAL.md line 49:
    percentages of S1, S2, Spatial, O1, O2, Object, mean -> successes out of 50 per task."""
    path, line_no = PAPER_SOURCE
    line = path.read_text().splitlines()[line_no - 1]
    assert line.startswith("| π0（只在训练任务上微调，只给指令）"), line
    vals = [float(x) for x in re.findall(r"\|\s*([0-9.]+)\s*(?=\|)", line)]
    s1, s2, spatial, o1, o2, obj, _mean = vals
    out = {k: round(v / 100 * 50) for k, v in (("S1", s1), ("S2", s2), ("O1", o1), ("O2", o2))}
    assert out["S1"] + out["S2"] == round(spatial) and out["O1"] + out["O2"] == round(obj)
    return {"per_task": out, "Spatial": out["S1"] + out["S2"], "Object": out["O1"] + out["O2"],
            "total": sum(out.values()), "source": f"{path} line {line_no}", "line": line}


def paper_side(k_paper: int, n: int, lo: float, hi: float) -> str:
    """GOAL.md 6: the paper's count inside the model's Wilson interval -> consistent; otherwise the side of the
    interval the paper's value lies on, read as the model being lower / higher than the paper."""
    f = k_paper / n
    if lo <= f <= hi:
        return "和论文一致"
    return "低于论文" if f > hi else "高于论文"


class Cell:
    """One evaluation cell: task_XX.json (trials) and, when present, task_XX.layout.json (per-trial layout records)."""

    def __init__(self, path: pathlib.Path, key: str):
        self.path, self.key = pathlib.Path(path), key
        self.r = json.loads(self.path.read_text())
        lp = self.path.with_name(self.path.name.replace(".json", ".layout.json"))
        self.layout = json.loads(lp.read_text()) if lp.exists() else None
        self.success = {t["init_state"]: bool(t["success"]) for t in self.r["trials"]}
        assert sorted(self.success) == list(range(50)), self.path

    @property
    def k(self) -> int:
        return sum(self.success.values())

    @property
    def n(self) -> int:
        return len(self.success)

    def trials(self) -> dict[int, dict]:
        return {t["init_state"]: t for t in self.layout["trials"]} if self.layout else {}


def load(path) -> Cell | None:
    p = pathlib.Path(path)
    if not p.exists():
        return None
    return Cell(p, p.stem)


def paired(a: dict[str, Cell], b: dict[str, Cell], keys) -> dict:
    """Paired comparison of model a against model b over the given tasks: (task, init state) pairs."""
    bb = cc = ka = kb = n = 0
    for k in keys:
        for i in range(50):
            x, y = a[k].success[i], b[k].success[i]
            ka += x
            kb += y
            n += 1
            bb += x and not y
            cc += y and not x
    p = mcnemar_exact(bb, cc)
    return {"a": ka, "b": kb, "n": n, "diff": ka - kb, "a_only": bb, "b_only": cc, "discordant": bb + cc, "p": p,
            "verdict": verdict(ka - kb, p)}


def nearest_no_basket(fc: dict | None) -> str:
    """Nearest object at the first gripper close, the basket not counted (GOAL.md 6); NO_CLOSE if the gripper never
    closed."""
    if fc is None:
        return NO_CLOSE
    d = {k: v for k, v in fc["dist_objects_now"].items() if k != BASKET}
    return min(d, key=d.get)


def fate(cell: Cell) -> dict:
    """Per cell: counts of the nearest object at the first close (basket excluded, NO_CLOSE separate), of each lifted
    object (max lift > 5 cm) and of each object that entered the basket (goal predicate true at some step)."""
    near, lifted, basket = {}, {}, {}
    trials = cell.trials()
    assert sorted(trials) == list(range(50)), cell.path
    for t in trials.values():
        o = nearest_no_basket(t["first_close"])
        near[o] = near.get(o, 0) + 1
        for x in t.get("lifted") or []:
            lifted[x] = lifted.get(x, 0) + 1
        for x, g in (t.get("goal_predicates") or {}).items():
            if g["first_step"] is not None:
                basket[x] = basket.get(x, 0) + 1
    srt = lambda d: dict(sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))  # noqa: E731
    return {"n": len(trials), "nearest_at_first_close": srt(near), "lifted": srt(lifted), "in_basket": srt(basket)}


def fate_rule(f: dict[str, dict], task: str) -> dict:
    """GOAL.md 6, question 6, for one model and one O task; f = {instruction: fate(cell)} for true, butter, empty.
    'by name': true -> nearest to the target >= 50% and butter -> nearest to the butter >= 50%;
    'ignores the name': the most frequent nearest object is the same under the three instructions and its shares
    differ pairwise by less than 20 percentage points; otherwise 'other' (described)."""
    share = {i: {o: c / f[i]["n"] for o, c in f[i]["nearest_at_first_close"].items()} for i in f}
    tgt = TARGET[task]
    t_share = share["true"].get(tgt, 0.0)
    b_share = share["butter"].get(BUTTER_OBJ, 0.0)
    modes = {i: max(share[i], key=lambda o: (share[i][o], o)) for i in share}
    same_mode = len(set(modes.values())) == 1
    m = next(iter(modes.values()))
    shares_m = [share[i].get(m, 0.0) for i in ("true", "butter", "empty")]
    spread = max(shares_m) - min(shares_m)
    if t_share >= 0.5 and b_share >= 0.5:
        rule = "按物体名找目标"
    elif same_mode and spread < 0.20:
        rule = "不看物体名"
    else:
        rule = "其他"
    return {"target_share_true": t_share, "butter_share_butter": b_share, "modes": modes, "same_mode": same_mode,
            "mode_shares": dict(zip(("true", "butter", "empty"), shares_m)), "mode_spread": spread, "rule": rule}


CN = {"milk_1": "牛奶", "tomato_sauce_1": "番茄酱罐", "butter_1": "黄油", "cream_cheese_1": "奶油奶酪", "bbq_sauce_1": "烧烤酱",
      "orange_juice_1": "橙汁", "chocolate_pudding_1": "巧克力布丁", "ketchup_1": "番茄酱瓶", "alphabet_soup_1": "字母汤",
      "salad_dressing_1": "沙拉酱", "basket_1": "篮子", NO_CLOSE: "没合夹爪"}


def cn(o: str) -> str:
    """Chinese name of a LIBERO-Object object for the report text (figures keep the simulator names)."""
    return CN.get(o, o)


def fmt_ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100 * lo:.0f}, {100 * hi:.0f}]"


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"
