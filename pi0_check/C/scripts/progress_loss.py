"""Writes the M2 loss table (GOAL_C.md 3.4: the loss every 1000 steps, next to B0's training curve) into
pi0_check/C/PROGRESS.md between the markers <!-- loss table start --> and <!-- loss table end -->; copied from
pi0_check/B/scripts/progress_loss.py (f091566) with the pi0_check/C paths and a B0 column. pc_b0_32 from
logs/train_monitor.json (scripts/train_monitor.py); B0 parsed here from contextflow_pi05/logs/train_b0.log (read only)
the same way: per 1000 steps the mean of the logged 50-step means of the loss and of the gradient norm.

  python3 scripts/progress_loss.py
"""

from __future__ import annotations

import json
import pathlib
import re

PCC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/pi0_check/C")
B0_LOG = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/logs/train_b0.log")
START, END = "<!-- loss table start -->", "<!-- loss table end -->"
STEP = re.compile(r"Step (\d+): grad_norm=([^,]+), loss=([^,]+), param_norm=(\S+)")


def per_1000(text: str) -> dict:
    per_k = {}
    for s, g, l, _ in STEP.findall(text):
        per_k.setdefault(int(s) // 1000, []).append((float(l), float(g)))
    return {f"{k * 1000}-{k * 1000 + 999}": {"mean_loss": round(sum(x[0] for x in v) / len(v), 4),
                                            "mean_grad_norm": round(sum(x[1] for x in v) / len(v), 4), "n_logs": len(v)}
            for k, v in sorted(per_k.items())}


def main() -> None:
    mon = json.loads((PCC / "logs/train_monitor.json").read_text())
    runs = dict(mon["runs"])
    runs["b0（B0，`$CF/logs/train_b0.log`）"] = {"loss_per_1000": per_1000(B0_LOG.read_text(errors="replace"))}
    keys = sorted({k for r in runs.values() for k in r.get("loss_per_1000", {})}, key=lambda k: int(k.split("-")[0]))
    lines = [START, "", f"（`logs/train_monitor.json`，{mon['time_utc']} UTC；每格是该 1000 步里每 50 步一次的 loss 记录的平均，括号里是梯度范数；"
             "B0 一列由本脚本用同样的方法从 B0 的训练日志算出）", "",
             "| 步 | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for k in keys:
        cells = []
        for r in runs.values():
            v = r.get("loss_per_1000", {}).get(k)
            cells.append("—" if v is None else f"{v['mean_loss']:.4f}（{v['mean_grad_norm']:.3f}）")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    st = []
    for c, r in mon["runs"].items():
        st.append(f"{c}：最后记录第 {r.get('last_step')} 步，最近中位 {r.get('median_s_per_step_recent')} s/步，预计还要 {r.get('eta_hours')} 小时，"
                  f"检查点 {r.get('checkpoints')}，NaN {r.get('nan')}，发散标记 {r.get('diverged')}")
    lines += ["", "- " + "\n- ".join(st), "", END]
    p = PCC / "PROGRESS.md"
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
