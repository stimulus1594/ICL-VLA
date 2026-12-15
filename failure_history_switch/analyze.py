"""Offline scoring of paired history-switch experiments. Never combines cohorts."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
import sys
from protocol import (
    CONTROLS,
    HERE,
    PREFIX_PAIRS,
    REPLAN,
    SWITCH,
    TASKS,
    arms,
    digest,
    grids,
    indices,
    jobs,
    load,
    order,
    path,
    require,
    save_json,
    version,
)
from summary import paired, sensitivity, save_csv, save_text


def check_pairing(suite, tid, phase, r):
    f = r["first"]
    aa = r["arms"]
    i = r["init"]
    if f["success"]:
        require(not aa, "unexpected retries after success")
        return
    require(set(aa) == set(arms(phase)), "missing or extra retry")
    require(r["grids"] == grids(f["steps"]), "sample grid mismatch")
    require(
        set(r["source_sha256"]) == {"top", "wrist", "actions", "state"}
        and all(len(h) == 64 for h in r["source_sha256"].values()),
        "incomplete source hashes",
    )
    seed = (
        {"libero_goal": 3, "libero_object": 2, "libero_spatial": 1}[suite] * 10000000
        + tid * 100000
        + i * 100
        + 2
    )
    require(r["order"] == order(seed, phase), "branch order mismatch")
    for arm, (pre, post) in arms(phase).items():
        a = aa[arm]
        n = a["executed"]
        require(
            a["branch"] == arm
            and a["attempt"] == 2
            and a["policy_seed"] == seed
            and a["scene"] == f["scene"]
            and a["np_rng_before_reset"] == f["np_rng_before_reset"]
            and a["eef_path"][0] == f["eef_path"][0]
            and a["l2"]["theta_deg"] == f["l2"]["theta_deg"]
            and not a["l2"]["compensate"],
            "reset mismatch",
        )
        require(
            isinstance(a["success"], bool) and n == len(a["eef_path"]) - 1 and n > 0,
            "invalid outcome or path",
        )
        require(
            a["num_inferences"] == math.ceil(n / REPLAN)
            and a["cache_path"] == [pre if j < SWITCH else post for j in range(0, n, REPLAN)],
            "wrong cache schedule",
        )
        require(
            len(a["commands"]) == min(n, SWITCH + REPLAN)
            and all(len(c) == 7 and all(map(math.isfinite, c)) for c in a["commands"]),
            "invalid command log",
        )
        require(
            len(a["query_sha256"]) == min(1 + SWITCH // REPLAN, a["num_inferences"])
            and all(len(x) == 3 and all(len(z) == 64 for z in x) for x in a["query_sha256"]),
            "missing replan state",
        )
        require(len(a["state_prefix"]) == min(SWITCH, n - int(a["success"])), "missing simulation state")
    for left, right in PREFIX_PAIRS:
        a, b = aa[left], aa[right]
        ok = (
            a["commands"][:SWITCH] == b["commands"][:SWITCH]
            and a["state_prefix"] == b["state_prefix"]
            and a["query_sha256"] == b["query_sha256"]
            and a["eef_path"][: SWITCH + 1] == b["eef_path"][: SWITCH + 1]
        )
        require(ok, f"pre-switch mismatch: {suite}/{tid}/{i} {left},{right}")
        if min(a["executed"], b["executed"]) <= SWITCH:
            require(
                a["executed"] == b["executed"] and a["success"] == b["success"], "unmatched early end"
            )


def verify(job, d):
    name, theta, phase = job
    suite, tid = TASKS[name]
    require(job in jobs("mirror" if phase == "mirror" else "test"), "unexpected job")
    require(
        (d["task"], d["theta"], d["phase"], d["suite"], d["tid"]) == (name, theta, phase, suite, tid),
        "wrong output",
    )
    require(
        d["version"] == version()
        and d["checkpoint"].endswith("/e51_h/run/9999")
        and d["render"] == "colorspace_linear"
        and d["seed"] == 7
        and d["replan_steps"] == REPLAN,
        "configuration drift",
    )
    require([r["init"] for r in d["trials"]] == list(indices(phase)), "wrong initial states")
    for r in d["trials"]:
        f = r["first"]
        require(
            f["attempt"] == 1
            and f["l2"]["theta_deg"] == (theta if r["init"] % 2 == 0 else -theta)
            and not f["l2"]["compensate"]
            and f["context"]["context_steps"] is None
            and isinstance(f["success"], bool),
            "invalid first attempt",
        )
        check_pairing(suite, tid, phase, r)


def fingerprint(r):
    return (
        digest(r["first"]),
        r.get("source_sha256"),
        r.get("order"),
        {
            k: (digest(v), v["commands"], v["cache_path"], v["query_sha256"], v["state_prefix"])
            for k, v in r["arms"].items()
        },
    )


def collect(out, split):
    meta = load(out / "launch.json")
    require(meta["cohort"] == split, "attempted to mix sign cohorts")
    require(meta["version"] == version() and len({p[0] for p in meta["devices"]}) == 8, "bad manifest")
    primary = {}
    replicas = []
    sources = set()
    for i, job in enumerate(jobs(split)):
        d = load(path(out, job))
        verify(job, d)
        require(
            [d["cuda"], d["egl"]] == meta["devices"][i % 8] and d["host"] == meta["host"],
            "device mismatch",
        )
        sources.add((d["checkpoint"], tuple(sorted(d["code"].items()))))
        if job[2] == "replica":
            for r, s in zip(primary[job[0]][:2], d["trials"], strict=True):
                replicas.append(
                    dict(task=job[0], initial=r["init"], ok=fingerprint(r) == fingerprint(s))
                )
        else:
            primary[job[0]] = d["trials"]
    require(len(sources) == 1 and set(primary) == set(TASKS), "mixed sources or incomplete tasks")
    if split == "test":
        save_json(out / "replicas.json", replicas)
        require(len(replicas) == 4 and all(v["ok"] for v in replicas), "replicas failed")
    return primary


def direction(a, b):
    a, b = ([complex(*v[:2]) for v in arm["commands"][SWITCH : SWITCH + REPLAN]] for arm in (a, b))
    if min(len(a), len(b)) < REPLAN or min(abs(sum(a)), abs(sum(b))) < 1e-6:
        return None
    z = sum(a) * sum(b).conjugate()
    return round(abs(math.degrees(math.atan2(z.imag, z.real))), 5)


def holm(primary):
    last = 0.0
    for i, p in enumerate(sorted(primary, key=lambda z: z["p_exact_nominal"])):
        last = max(last, min(1.0, (len(primary) - i) * p["p_exact_nominal"]))
        p["holm"] = last


def report(out, split="test"):
    data = collect(out, split)
    refs = load(HERE / "reference.json") if split == "test" else {}
    rows = []
    audits = []
    traces = []
    for task, block in data.items():
        for r in block:
            f = r["first"]
            a = r["arms"]
            i = r["init"]
            base = dict(
                task=task, initial=i, theta=f["l2"]["theta_deg"], first_success=int(f["success"])
            )
            audit = base.copy()
            if refs:
                ref = refs[f"{task}-{i}"]
                audit["match_first"] = ref["first"] == digest(f)
                audit["match_source"] = ref.get("source_sha256") == r.get("source_sha256")
                for k in CONTROLS:
                    audit["match_" + k] = ref.get(k) == (digest(a[k]) if a else None)
            audits.append(audit)
            if not a:
                continue
            rows.append({**base, **{k: int(a[k]["success"]) for k in arms(split)}})
            for left, right in PREFIX_PAIRS:
                x, y = a[left], a[right]
                rec = dict(
                    **base,
                    pair=left + "-" + right,
                    seed=x["policy_seed"],
                    switched=int(x["executed"] > SWITCH),
                    left_success=int(x["success"]),
                    right_success=int(y["success"]),
                    post_xy_gap_deg=direction(x, y),
                )
                for j in (25, 30, 40, 50, 60, 70):
                    rec[f"gap_{j}_mm"] = (
                        round(math.dist(x["eef_path"][j], y["eef_path"][j]) * 1000, 6)
                        if j <= min(x["executed"], y["executed"])
                        else None
                    )
                traces.append(rec)
    require(len(audits) == 90, "incomplete cohort")
    folder = out / split
    save_csv(folder / "checks.csv", audits)
    require(rows, "no failures for conditional comparison")
    comparisons = list(PREFIX_PAIRS) + [
        ("S1", "S3"),
        ("S4", "S2"),
        ("S1", "S2"),
        ("S1", "empty"),
        ("S2", "empty"),
    ]
    if split == "test":
        comparisons.extend([("S1", k) for k in ("QU", "VU", "VQ")])
        comparisons.extend([(k, "empty") for k in ("V", "Q", "U", "VQ", "VU", "QU")])
        comparisons.extend([("X1", "S2"), ("S1", "X2"), ("X2", "S2"), ("S1", "X1")])
    totals = []
    paired_rows = []
    for key in [*TASKS, "all"]:
        items = [r for r in rows if key == "all" or r["task"] == key]
        for k in arms(split):
            n = len(items)
            ok = sum(r[k] for r in items)
            totals.append(
                dict(task=key, arm=k, n=n, success=ok, pct=round(100 * ok / n, 3) if n else None)
            )
        if not items:
            continue
        for left, right in comparisons:
            z = dict(task=key, **paired(items, left, right), lo=None, hi=None, holm=None)
            if key == "all":
                z["lo"], z["hi"] = sensitivity(items, left, right)
            paired_rows.append(z)
    main = [p for p in paired_rows if p["task"] == "all" and (p["A"], p["B"]) in PREFIX_PAIRS]
    if split == "test":
        holm(main)
    summary = [s for s in totals if s["task"] == "all"]
    stats = []
    for a, b in PREFIX_PAIRS:
        block = [t for t in traces if t["pair"] == a + "-" + b]
        for measure in ["post_xy_gap_deg"] + [f"gap_{k}_mm" for k in (25, 30, 40, 50, 60, 70)]:
            vs = [t[measure] for t in block if t[measure] is not None]
            stats.append(
                dict(
                    pair=a + "-" + b,
                    measure=measure,
                    n=len(vs),
                    median=statistics.median(vs) if vs else None,
                )
            )
    mismatches = sum(any(x is False for x in r.values()) for r in audits) if refs else None
    f = len(rows)
    metrics = dict(
        split=split,
        queries=90,
        first_failures=f,
        policy_executions=90 + f * len(arms(split)),
        pre_switch_checks=len(traces),
        early_ends=sum(not r["switched"] for r in traces),
        archive_mismatches=mismatches,
        primary=main,
        overall=summary,
        trace_stats=stats,
    )
    for name, v in [
        ("queries", rows),
        ("by_task", totals),
        ("pairs", paired_rows),
        ("paired_traces", traces),
        ("trace_stats", stats),
    ]:
        save_csv(folder / (name + ".csv"), v)
    save_json(folder / "metrics.json", metrics)
    lines = [
        "# 失败历史切换与模态消融" if refs else "# 偏差反号复查（单独描述）",
        "",
        f"90 个初态，首败 {f} 个。每个分支的分母均为 {f}。切换前一致性检查通过 {len(traces)} 对，其中 {metrics['early_ends']} 对在切换前结束。",
    ]
    if refs:
        lines.append(f"与上轮有差异的初态 {mismatches}/90。跨卡复核 4/4，未计入主表。")
        if mismatches:
            lines.append("**存档未完全复现，须查 checks.csv，不跨轮拼接。**")
    lines += ["", "| 条件 | 成功数 | 成功率 |", "|---|---:|---:|"]
    for z in summary:
        lines.append(f"| {z['arm']} | {z['success']} | {z['pct']:.1f}% |")
    lines += [
        "",
        "| 共同起步的配对 | 独有成功 | 差值（百分点） | 95% 区间 | 原始 p | Holm p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for z in main:
        adj = f"{z['holm']:.4g}" if z["holm"] is not None else "—"
        lines.append(
            f"| {z['A']} − {z['B']} | {z['A_wins']} / {z['B_wins']} | {z['delta_pp']:+.2f} | [{z['lo']:+.1f}, {z['hi']:+.1f}] | {z['p_exact_nominal']:.4g} | {adj} |"
        )
    lines += [
        "",
        "S1 全程完整，S2 全程稀疏，S3 在执行 25 步后从稀疏切到完整，S4 从完整切到稀疏。两项差值为正均表示后段完整历史更好。区间仅针对本批任务，其他比较见 pairs.csv。",
        "",
    ]
    save_text(folder / "report.md", "\n".join(lines))
    print("\n".join(lines))
    return metrics


if __name__ == "__main__":
    import h20

    out = Path(sys.argv[1]).resolve()
    with h20.locked(out):
        report(out, sys.argv[2] if len(sys.argv) > 2 else "test")
