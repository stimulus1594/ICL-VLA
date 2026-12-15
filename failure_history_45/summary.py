"""Archive recount and paired evaluation summaries. Only Python's standard library required."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {
    "goal07": ("libero_goal", 7),
    "goal08": ("libero_goal", 8),
    "object04": ("libero_object", 4),
    "object09": ("libero_object", 9),
    "spatial04": ("libero_spatial", 4),
    "spatial06": ("libero_spatial", 6),
}
ARMS = ("empty", "own", "same", "opposite", "fit")
PREFIX = 25


def package_id():
    return hashlib.sha256(
        (HERE / "experiment.py").read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()[:20]


def save_text(path, s):
    p = path.with_suffix(path.suffix + ".tmp")
    p.write_text(s, encoding="utf-8")
    p.replace(path)


def save_json(path, d):
    save_text(path, json.dumps(d, ensure_ascii=False, allow_nan=False, indent=1) + "\n")


def save_csv(path, rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    save_text(path, s.getvalue())


def digest(a):
    body = [
        a["scene"],
        a["steps"],
        bool(a["success"]),
        a["policy_seed"],
        a["l2"]["theta_deg"],
        a["eef_path"],
    ]
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def paired(rows, a, b):
    x = sum(bool(r[a]) and not r[b] for r in rows)
    y = sum(bool(r[b]) and not r[a] for r in rows)
    p = min(1.0, 2 * sum(math.comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y))
    return {
        "A": a,
        "B": b,
        "n": len(rows),
        "A_wins": x,
        "B_wins": y,
        "delta_pp": round(100 * (x - y) / len(rows), 3),
        "p_exact_nominal": p,
    }


def sensitivity(rows, a, b):
    """Paired resampling within each of the fixed tasks. Not a population-of-tasks interval."""
    rng = random.Random(4512)
    groups = [[r[a] - r[b] for r in rows if r["task"] == k] for k in sorted({r["task"] for r in rows})]
    draws = sorted(
        sum(sum(rng.choices(g, k=len(g))) for g in groups) * 100 / len(rows) for _ in range(5000)
    )
    return (round(draws[124], 1), round(draws[4874], 1))


def archive(ll, out):
    out.mkdir(parents=True, exist_ok=True)
    refs = {}
    table = []
    total = []
    for key, (suite, tid) in TASKS.items():
        f = ll / f"outputs/eval/e51t_h/l2_t45/{suite}/task_{tid:02d}.json"
        d = json.loads(f.read_text())
        trials = d["trials"]
        if (d["config"], d["env_seed"], d["replan_steps"], d["render"]) != (
            "e51_h",
            7,
            5,
            "colorspace_linear",
        ):
            raise ValueError(f)
        if [t["init_state"] for t in trials] != list(range(35, 50)):
            raise ValueError(f)
        block = []
        for t in trials:
            (first,) = t["attempts"]
            h = t["branches"]["history"]
            r = t["branches"]["no_history"]
            if len(h) != 3 or len(r) != 3 or abs(first["l2"]["theta_deg"]) != 45:
                raise ValueError(f)
            for u, v in zip(h, r):
                if u["policy_seed"] != v["policy_seed"] or not (
                    first["scene"] == u["scene"] == v["scene"]
                ):
                    raise ValueError(f)
            record = {
                "task": key,
                "init": t["init_state"],
                "theta": first["l2"]["theta_deg"],
                "first": int(first["success"]),
            }
            for k in range(1, 4):
                for label, seq in [("H", h), ("R", r)]:
                    record[f"{label}_by{k + 1}"] = int(
                        first["success"] or any(a["success"] for a in seq[:k])
                    )
            if not first["success"]:
                record.update(own=int(h[0]["success"]), empty=int(r[0]["success"]))
            refs[f"{key}_{t['init_state']}"] = {
                "first": digest(first),
                "own": digest(h[0]),
                "empty": digest(r[0]),
            }
            block.append(record)
        table.append(archive_row(key, block))
        total.extend(block)
    table.append(archive_row("all", total))
    save_json(out / "reference.json", refs)
    save_csv(out / "archive.csv", table)
    print(json.dumps(table[-1], indent=2))


def archive_row(name, items):
    fail = [r for r in items if not r["first"]]
    stat = paired(fail, "own", "empty")
    return dict(
        task=name,
        n=len(items),
        first=sum(r["first"] for r in items),
        failed_first=len(fail),
        own2=sum(r["own"] for r in fail),
        empty2=sum(r["empty"] for r in fail),
        own_only=stat["A_wins"],
        empty_only=stat["B_wins"],
        delta2_pp=stat["delta_pp"],
        p_exact_nominal=stat["p_exact_nominal"],
        **{k: sum(r[k] for r in items) for k in items[0] if "_by" in k},
    )


def verify_rows(d, replica=False):
    key = d["task"]
    if (d["suite"], d["tid"]) != TASKS[key] or d["render"] != "colorspace_linear" or d["seed"] != 7:
        raise ValueError("unexpected task or environment")
    if d["prefix"] != PREFIX or d["replan_steps"] != 5 or d["version"] != package_id():
        raise ValueError("incompatible experiment protocol")
    if bool(d.get("replica", False)) != replica:
        raise ValueError("replica and primary results cannot be interchanged")
    if [r["init"] for r in d["trials"]] != list(range(35, 37 if replica else 50)):
        raise ValueError("missing or duplicate queries")
    for r in d["trials"]:
        f = r["first"]
        arms = r["arms"]
        expected = 45 if r["init"] % 2 == 0 else -45
        if f["attempt"] != 1 or f["l2"]["theta_deg"] != expected or f["l2"]["compensate"]:
            raise ValueError("unexpected first attempt")
        if set(arms) != (set() if f["success"] else set(ARMS)):
            raise ValueError("incomplete branches")
        if not arms:
            continue
        if len({a["policy_seed"] for a in arms.values()}) != 1:
            raise ValueError("unequal retry noise seeds")
        if r["same_state_sha256"] == r["opposite_state_sha256"]:
            raise ValueError("unverified perturbation")
        for k, a in arms.items():
            if (
                a["np_rng_before_reset"] != f["np_rng_before_reset"]
                or a["eef_path"][0] != f["eef_path"][0]
                or not isinstance(a["success"], bool)
            ):
                raise ValueError("reset, pose or success mismatch")
            if len(a["first5_cmd_xy"]) != 5 or not all(
                len(x) == 2 and all(math.isfinite(v) for v in x) for x in a["first5_cmd_xy"]
            ):
                raise ValueError("invalid action prefix")
            if (a["scene"], a["l2"]["theta_deg"], a["attempt"], a["branch"]) != (
                f["scene"],
                expected,
                2,
                k,
            ):
                raise ValueError("retry condition mismatch")
            if a["l2"]["compensate"] or a["policy_seed"] is None:
                raise ValueError("invalid retry")
            if a["context"]["context_steps"] != dict(same=PREFIX, opposite=PREFIX, own=f["steps"]).get(
                k
            ):
                raise ValueError("invalid history length")


def angle(base, xy, theta):
    a, b = (complex(sum(v[0] for v in chunk), sum(v[1] for v in chunk)) for chunk in (base, xy))
    if min(abs(a), abs(b)) < 1e-6:
        return None
    z = b * a.conjugate()
    return round(-math.copysign(1, theta) * math.degrees(math.atan2(z.imag, z.real)), 3)


def summarize(out):
    refs = json.loads((HERE / "reference.json").read_text())
    rows = []
    checks = []
    versions = set()
    for key in TASKS:
        f = out / (key + ".json")
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        verify_rows(d)
        if d["task"] != key:
            raise ValueError(f"task/file mismatch: {f}")
        versions.add((d["checkpoint"], tuple(sorted(d["code"].items()))))
        for r in d["trials"]:
            a = r["arms"]
            theta = r["first"]["l2"]["theta_deg"]
            ref = refs[f"{key}_{r['init']}"]
            match = {
                k: digest(v) == ref[k]
                for k, v in [("first", r["first"])] + [(k, a[k]) for k in ("own", "empty") if a]
            }
            checks.append(
                dict(
                    task=key,
                    init=r["init"],
                    first=int(r["first"]["success"]),
                    archive_match=all(match.values()),
                )
            )
            if not a:
                continue
            x = dict(
                task=key,
                init=r["init"],
                theta=theta,
                seed=a["empty"]["policy_seed"],
                estimate=round(r["theta_est"], 3),
                scene=r["first"]["scene"],
                fallback=r["estimate_fallback"],
                **{k: int(a[k]["success"]) for k in ARMS},
            )
            for k in ARMS[1:]:
                x[k + "_turn5"] = angle(a["empty"]["first5_cmd_xy"], a[k]["first5_cmd_xy"], theta)
            rows.append(x)
    if len(versions) != 1:
        raise ValueError("no results or multiple checkpoints/code versions")
    if not rows:
        raise ValueError("no failed first attempt")
    keys = sorted({r["task"] for r in checks})
    tag = "6 个任务" if len(keys) == 6 else f"仅完成 {len(keys)}/6 个任务"
    lines = [
        "# 45° 失败历史配对评测",
        "",
        f"{tag}。结果来自本次重跑。",
        "",
        f"首试成功 {sum(r['first'] for r in checks)}/{len(checks)}，纳入第二次比较 {len(rows)} 个。",
        f"与存档一致的查询 {sum(r['archive_match'] for r in checks)}/{len(checks)}。",
    ]
    if any(not r["archive_match"] for r in checks):
        lines += ["**部分轨迹与旧记录不同。请单独报告本次结果，不能和旧记录拼接。**"]
    lines += [
        "",
        "| 任务 | 首次失败 | 空历史 | 完整历史 | 同向短历史 | 反向短历史 | 显式校正 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    comparisons = []
    for key in keys + ["all"]:
        rr = [r for r in rows if key == "all" or r["task"] == key]
        lines.append(
            "| " + " | ".join(map(str, [key, len(rr)] + [sum(r[k] for r in rr) for k in ARMS])) + " |"
        )
        if rr:
            for a, b in [
                ("same", "opposite"),
                ("same", "empty"),
                ("opposite", "empty"),
                ("own", "empty"),
                ("fit", "empty"),
                ("same", "fit"),
            ]:
                comparisons.append(dict(task=key, **paired(rr, a, b)))
    lines += [
        "",
        "下表给出同一批首试失败上的配对结果。same 和 opposite 只改变历史响应方向。fit 用估计角校正空历史策略。",
        "",
        "| A − B | 差值（百分点） | 仅 A 成功 | 仅 B 成功 | 双侧 McNemar p |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        if c["task"] == "all":
            lines.append(
                f"| {c['A']} − {c['B']} | {c['delta_pp']:+.1f} | {c['A_wins']} | {c['B_wins']} | {c['p_exact_nominal']:.3g} |"
            )
    lines += [
        "",
        "主比较是 same − opposite。其余为机制诊断。p 值未经多重比较校正，条件限定在本批任务与种子。",
        "",
    ]
    low, high = sensitivity(rows, "same", "opposite")
    direct = [r for r in rows if r["same_turn5"] is not None and r["opposite_turn5"] is not None]
    flips = sum(r["same_turn5"] > 0 and r["opposite_turn5"] < 0 for r in direct)
    lines.append(
        f"- 主差值按任务内配对重采样 5,000 次的 95% 百分位区间为 [{low:+.1f}, {high:+.1f}] 个百分点。只描述这批任务，极端计数时区间可能退化。"
    )
    lines.append(
        f"- 同向时朝补偿方向偏转、反向时转向另一侧的配对共 {flips}/{len(direct)}。指令合向量过小的配对不计方向。"
    )
    for k in ("own", "same", "opposite", "fit"):
        vals = [r[k + "_turn5"] for r in rows if r[k + "_turn5"] is not None]
        if vals:
            lines.append(
                f"- {k} 相对空历史的前五步指令合向量朝当前偏差的补偿方向偏转 {sum(v > 0 for v in vals)}/{len(vals)}，中位数 {statistics.median(vals):.1f}°。"
            )
    err = [abs((r["estimate"] - r["theta"] + 180) % 360 - 180) for r in rows]
    lines.append(
        f"- 显式估计角的绝对误差中位数为 {statistics.median(err):.1f}°，退回零校正 {sum(r['fallback'] for r in rows)} 次。"
    )
    save_json(
        out / "metrics.json",
        dict(
            tasks=keys,
            queries=len(checks),
            first_failures=len(rows),
            archive_matches=sum(r["archive_match"] for r in checks),
            main_pair=paired(rows, "same", "opposite"),
            ci95_pp=[low, high],
            turn_eligible=len(direct),
            turn_flips=flips,
            successes={arm: sum(r[arm] for r in rows) for arm in ARMS},
        ),
    )
    save_csv(out / "checks.csv", checks)
    save_csv(out / "queries.csv", rows)
    save_csv(out / "pairs.csv", comparisons)
    save_text(out / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["archive", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--ll", type=Path)
    opt = p.parse_args()
    if opt.mode == "archive":
        if opt.ll is None:
            p.error("--ll is required to recount")
        archive(opt.ll, opt.folder)
    else:
        summarize(opt.folder)
