"""Writes the M2 loss table (GOAL.md 4.4: the loss every 1000 steps) into pi0_check/B/PROGRESS.md between the markers
<!-- loss table start --> and <!-- loss table end -->, from logs/train_monitor.json (scripts/train_monitor.py): per run and
per 1000 steps the mean of the logged 50-step means of the loss and of the gradient norm.

  python3 scripts/progress_loss.py
"""

from __future__ import annotations

import json
import pathlib

PB = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/pi0_check/B")
START, END = "<!-- loss table start -->", "<!-- loss table end -->"


def main() -> None:
    mon = json.loads((PB / "logs/train_monitor.json").read_text())
    runs = mon["runs"]
    keys = sorted({k for r in runs.values() for k in r.get("loss_per_1000", {})}, key=lambda k: int(k.split("-")[0]))
    lines = [START, "", f"（`logs/train_monitor.json`，{mon['time_utc']} UTC；每格是该 1000 步里每 50 步一次的 loss 记录的平均，括号里是梯度范数）", "",
             "| 步 | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for k in keys:
        cells = []
        for r in runs.values():
            v = r.get("loss_per_1000", {}).get(k)
            cells.append("—" if v is None else f"{v['mean_loss']:.4f}（{v['mean_grad_norm']:.3f}）")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    st = []
    for c, r in runs.items():
        st.append(f"{c}：最后记录第 {r.get('last_step')} 步，最近中位 {r.get('median_s_per_step_recent')} s/步，预计还要 {r.get('eta_hours')} 小时，"
                  f"检查点 {r.get('checkpoints')}，NaN {r.get('nan')}，发散标记 {r.get('diverged')}")
    lines += ["", "- " + "\n- ".join(st), "", END]
    p = PB / "PROGRESS.md"
    s = p.read_text()
    block = "\n".join(lines)
    if START in s:
        a, b = s.index(START), s.index(END) + len(END)
        s = s[:a] + block + s[b:]
    else:
        s = s.rstrip("\n") + "\n\n" + block + "\n"
    p.write_text(s)
    print(block)


if __name__ == "__main__":
    main()
