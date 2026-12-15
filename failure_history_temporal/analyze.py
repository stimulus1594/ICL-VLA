"""Read-only on task JSON. Rebuild paired tables without models or GPUs."""

from __future__ import annotations
import csv, io, math, random, statistics, sys
from pathlib import Path
from protocol import (
    ANGLES,
    BASE,
    HERE,
    MASKS,
    PRIMARY,
    TASKS,
    TEST,
    VAL,
    digest,
    indices,
    jobs,
    load,
    path,
    require,
    save_json,
    version,
    windows,
    window_spec,
)
from summary import angle, paired, save_text


def verify(job, d):
    key, theta, phase = job
    suite, tid = TASKS[key]
    require(
        (d["task"], d["theta"], d["phase"], d["suite"], d["tid"]) == (key, theta, phase, suite, tid),
        "wrong job",
    )
    require(theta in (ANGLES if phase == "val" else [45]), "split mismatch")
    require(
        d["version"] == version()
        and d["render"] == "colorspace_linear"
        and d["seed"] == 7
        and d["replan_steps"] == 5
        and d["checkpoint"].endswith("/e51_h/run/9999"),
        "protocol drift",
    )
    require(
        [x["init"] for x in d["trials"]] == list(indices(phase)),
        "incomplete or duplicated initial states",
    )
    for r in d["trials"]:
        i = r["init"]
        f = r["first"]
        signed = theta if i % 2 == 0 else -theta
        require(
            f["attempt"] == 1
            and f["l2"]["theta_deg"] == signed
            and not f["l2"]["compensate"]
            and f["context"]["context_steps"] is None
            and isinstance(f["success"], bool),
            "invalid first attempt",
        )
        if f["success"]:
            require(not r["arms"], "retry after success")
            continue
        w = windows(key, i, f["steps"], (f["first_close"] or {}).get("step"), phase)
        require(sorted(r["arms"]) == sorted(w) == sorted(r["order"]), "branch set")
        s = {"libero_goal": 3, "libero_object": 2, "libero_spatial": 1}[suite]
        seed = s * 10000000 + tid * 100000 + i * 100 + 2
        for k, v in r["arms"].items():
            require(v["window"] == window_spec(k, w[k]), f"bad window {job} {i} {k}")
            require(v["context"]["context_steps"] == (len(w[k]) or None), "bad context length")
            if k in MASKS:
                require(v["context"]["context_source"] == "mask", "missing mask")
            require(
                v["attempt"] == 2
                and v["branch"] == k
                and v["policy_seed"] == seed
                and v["l2"]["theta_deg"] == signed
                and not v["l2"]["compensate"]
                and v["scene"] == f["scene"]
                and v["np_rng_before_reset"] == f["np_rng_before_reset"]
                and v["eef_path"][0] == f["eef_path"][0]
                and isinstance(v["success"], bool),
                "mismatched retry",
            )
            require(
                len(v["first5_cmd_xy"]) == 5
                and all(len(x) == 2 and all(math.isfinite(y) for y in x) for x in v["first5_cmd_xy"]),
                "invalid first five commands",
            )


def readable(rows, keys, dst):
    s = io.StringIO()
    c = csv.DictWriter(s, fieldnames=keys, lineterminator="\n")
    c.writeheader()
    c.writerows(rows)
    save_text(dst, s.getvalue())


def fingerprint(row):
    return [
        digest(row["first"]),
        row.get("source_sha256"),
        {k: [digest(v), v["first5_cmd_xy"], v["window"]] for k, v in row["arms"].items()},
    ]


def collect(out, phase):
    meta = load(out / "launch.json")
    require(meta["version"] == version(), "launch version mismatch")
    data = {}
    rep = []
    versions = set()
    for idx, job in enumerate(jobs(phase)):
        d = load(path(out, job))
        verify(job, d)
        require([d["cuda"], d["egl"]] == meta["devices"][idx % 8], "device assignment mismatch")
        versions.add((d["checkpoint"], tuple(sorted(d["code"].items()))))
        if job[2] == "replica":
            base = data[job[0], job[1]]
            for a, b in zip(base["trials"][:2], d["trials"], strict=True):
                rep.append(
                    dict(
                        task=job[0],
                        init=a["init"],
                        ok=fingerprint(a) == fingerprint(b) and d["cuda"] != base["cuda"],
                    )
                )
        else:
            data[job[:2]] = d
    require(len(versions) == 1, "checkpoints or input source hashes differ")
    if phase == "test":
        save_json(out / "replicas.json", rep)
        require(len(rep) == 4 and all(t["ok"] for t in rep), "cross-device replica mismatch")
    return data, versions


def cluster_interval(rows, a, b):
    # Within each task, resample initial-state clusters jointly across all angles.
    # Each sampled cluster carries its success difference AND number of eligible pairs.
    groups = {}
    for r in rows:
        g = groups.setdefault(r["task"], {}).setdefault(r["init"], [0, 0])
        if a in r and b in r:
            g[0] += r[a] - r[b]
            g[1] += 1
    blocks = [list(g.values()) for g in groups.values()]
    rand = random.Random(4512)
    estimates = []
    for _ in range(5000):
        k = n = 0
        for block in blocks:
            for x, y in rand.choices(block, k=len(block)):
                k += x
                n += y
        if n:
            estimates.append(100 * k / n)
    if not estimates:
        return [None, None]
    estimates.sort()
    return [round(estimates[int(q * (len(estimates) - 1))], 3) for q in (0.025, 0.975)]


def holm(primary):
    # Keep all three preregistered contrasts in the family even if one has no pairs.
    ordered = sorted(primary, key=lambda r: r.get("p_exact_nominal", 1))
    last = 0.0
    for i, r in enumerate(ordered):
        last = max(last, min(1.0, (len(PRIMARY) - i) * r.get("p_exact_nominal", 1)))
        if r["n"]:
            r["holm"] = last


def summarize(out, phase, data):
    refs = load(HERE / "frozen/reference.json") if phase == "test" else {}
    allrows = []
    details = []
    checks = []
    for (task, theta), d in data.items():
        for r in d["trials"]:
            i = r["init"]
            a = r["first"]
            arms = r["arms"]
            cl = (a["first_close"] or {}).get("step")
            key = f"{task}-{i}"
            match = {"task": task, "init": i, "theta": theta, "first_success": int(a["success"])}
            if refs:
                match["first"] = digest(a) == refs[key]["first"]
                for k in BASE:
                    match[k] = digest(arms[k]) == refs[key].get(k) if arms else ""
            checks.append(match)
            row = dict(task=task, init=i, theta=theta, first=int(a["success"]))
            for k, v in arms.items():
                row[k] = int(v["success"])
                spec = v["window"]
                ids = spec["indices"]
                details.append(
                    dict(
                        task=task,
                        initial=i,
                        theta=a["l2"]["theta_deg"],
                        arm=k,
                        first_steps=a["steps"],
                        first_close=cl,
                        source_count=len(ids),
                        start=ids[0] if ids else None,
                        end=ids[-1] if ids else None,
                        close_step_selected=cl in ids,
                        valid_vectors=len(spec["vector"]),
                        unique_vectors=len(set(spec["vector"])),
                        seed=v["policy_seed"],
                        ok=row[k],
                        turn5=angle(
                            arms["empty"]["first5_cmd_xy"], v["first5_cmd_xy"], a["l2"]["theta_deg"]
                        ),
                    )
                )
            allrows.append(row)
    require(
        len(allrows) == 90 and len({(r["task"], r["theta"], r["init"]) for r in allrows}) == 90,
        "missing query",
    )
    arms = TEST if phase == "test" else VAL
    failures = sum(1 - r["first"] for r in allrows)
    nclose = sum(x["arm"] == "B2" for x in details)
    require(len(details) == 10 * failures + nclose, "incomplete attempts")
    tasks = list(TASKS) + ["all"]
    aggregated = []
    pairs = []
    comparisons = (
        PRIMARY
        + [(k, "empty") for k in TEST if k != "empty"]
        + [("A6", "A1"), ("A6", "B3"), ("B2", "A1"), ("B2", "B3")]
        if phase == "test"
        else [(name, f"A{i}") for i, name in enumerate(MASKS, 1)]
    )
    for task in tasks:
        sub = [r for r in allrows if task == "all" or r["task"] == task]
        for k in arms:
            vals = [r[k] for r in sub if k in r]
            turns = [
                x["turn5"]
                for x in details
                if (task == "all" or x["task"] == task) and x["arm"] == k and x["turn5"] is not None
            ]
            aggregated.append(
                dict(
                    task=task,
                    arm=k,
                    n=len(vals),
                    success=sum(vals),
                    pct=round(100 * sum(vals) / len(vals), 2) if vals else None,
                    turn_n=len(turns),
                    toward=sum(v > 0 for v in turns),
                    turn_median=round(statistics.median(turns), 3) if turns else None,
                )
            )
        for a, b in comparisons:
            both = [r for r in sub if a in r and b in r]
            z = dict(
                task=task,
                A=a,
                B=b,
                n=len(both),
                success_A=sum(r[a] for r in both),
                success_B=sum(r[b] for r in both),
            )
            if both:
                z.update(paired(both, a, b))
                if phase == "val":
                    z.pop("p_exact_nominal")
                if task == "all":
                    z["lo"], z["hi"] = cluster_interval(both if phase == "test" else sub, a, b)
            pairs.append(z)
    overall = [r for r in pairs if r["task"] == "all"]
    if phase == "test":
        holm([r for r in overall if (r["A"], r["B"]) in PRIMARY])
    prefix = out / phase
    readable(
        details,
        [
            "task",
            "initial",
            "theta",
            "arm",
            "first_steps",
            "first_close",
            "source_count",
            "start",
            "end",
            "close_step_selected",
            "valid_vectors",
            "unique_vectors",
            "seed",
            "ok",
            "turn5",
        ],
        prefix / "trials.csv",
    )
    readable(checks, list(checks[0]), prefix / "checks.csv")
    readable(aggregated, list(aggregated[0]), prefix / "by_task.csv")
    readable(
        pairs,
        [
            "task",
            "A",
            "B",
            "n",
            "success_A",
            "success_B",
            "A_wins",
            "B_wins",
            "delta_pp",
            "lo",
            "hi",
            "p_exact_nominal",
            "holm",
        ],
        prefix / "pairs.csv",
    )
    drift = [r for r in checks if any(v is False for v in r.values())] if refs else []
    result = dict(
        split=phase,
        queries=len(allrows),
        failures=failures,
        retries=len(details),
        close_eligible=nclose if refs else None,
        archive_mismatch=drift,
        arms=[x for x in aggregated if x["task"] == "all"],
        pairs=overall,
    )
    if phase == "val":
        by_angle = []
        for theta in ANGLES:
            for a, b in comparisons:
                eligible = [r for r in allrows if r["theta"] == theta and a in r and b in r]
                aw = sum(r[a] and not r[b] for r in eligible)
                bw = sum(r[b] and not r[a] for r in eligible)
                by_angle.append(
                    dict(
                        theta_abs=theta,
                        A=a,
                        B=b,
                        n=len(eligible),
                        success_A=sum(r[a] for r in eligible),
                        success_B=sum(r[b] for r in eligible),
                        A_wins=aw,
                        B_wins=bw,
                        delta_pp=round(100 * (aw - bw) / len(eligible), 3) if eligible else None,
                    )
                )
        readable(by_angle, list(by_angle[0]), prefix / "by_angle.csv")
        result["by_angle"] = by_angle
    save_json(prefix / "metrics.json", result)
    lines = [
        "## " + ("±45° 正式诊断" if refs else "验证集 · 25°、28°、31°"),
        "",
        f"90 个查询条件，{failures} 个首败，{len(details)} 次配对重试。",
    ]
    if refs:
        lines.append(f"闭爪窗口可用 {nclose} 个。与上轮首试或可比重试有差异的查询共 {len(drift)} 个。")
        if drift:
            lines.append("**检查存档差异，只能使用本轮共同配对，不能把两轮结果拼接。**")
    lines += ["", "| 条件 | 成功 / 首败 | 成功率 | 前五步指令偏转中位数 |", "|---|---:|---:|---:|"]
    for x in result["arms"]:
        rate = f"{x['pct']:.1f}%" if x["n"] else "—"
        turn = f"{x['turn_median']:+.1f}°" if x["turn_n"] else "—"
        lines.append(f"| {x['arm']} | {x['success']} / {x['n']} | {rate} | {turn} |")
    lines += [
        "",
        "| 配对 | 有效数 | 仅左 / 仅右 | 差值（百分点） | 95% 区间 | Holm p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for z in overall:
        if refs and (z["A"], z["B"]) not in PRIMARY:
            continue
        label = z["A"] + " − " + z["B"]
        if not z["n"]:
            lines.append(f"| {label} | 0 | — | — | — | — |")
            continue
        p = f"{z['holm']:.4g}" if "holm" in z else "—"
        lines.append(
            f"| {label} | {z['n']} | {z['A_wins']} / {z['B_wins']} | {z['delta_pp']:+.2f} | [{z['lo']:+.2f}, {z['hi']:+.2f}] | {p} |"
        )
    lines += [
        "",
        "验证集按任务内初态整组重采样，保留角度相关性。正式组只比较双方可用的同一首败。区间限定在六个固定任务内。",
        "",
    ]
    save_text(prefix / "report.md", "\n".join(lines))
    return lines


def report(out, validation_only=False):
    val, v1 = collect(out, "val")
    lines = summarize(out, "val", val)
    if not validation_only:
        test, v2 = collect(out, "test")
        require(v1 == v2, "input change across phases")
        testlines = summarize(out, "test", test)
        save_text(
            out / "report.md", "\n".join(["# 失败历史的长度与片段位置", "", *testlines, "", *lines])
        )
    print("Validation complete" if validation_only else "Report: " + str(out / "report.md"))


if __name__ == "__main__":
    import h20

    out = Path(sys.argv[1]).resolve()
    with h20.locked(out):
        report(out)
