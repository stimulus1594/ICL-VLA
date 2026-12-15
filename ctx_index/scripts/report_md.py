"""Markdown of the ctx_index report (called by scripts/make_report.py with its numbers; figures by report_fig.py).
Every number in the text comes from N (numbers.json) or from the protocol of GOAL.md (scripts/check_report_numbers.py
checks this)."""

from __future__ import annotations

import make_report as R
import report_data as D
import report_fig as F


_d = R.dfmt


def _p(x):
    return "—" if x is None else f"{x:.2g}"


def _ci(r):
    return "—" if r is None else f"[{r['ci_pp'][0]:+.1f}, {r['ci_pp'][1]:+.1f}]"


def _seed(r):
    return "，在种子差别以内" if r and r.get("within_seed_difference") else ""


def _cls(r):
    """'class（diff pp [lo, hi]，p = x[，within the seed difference]）'"""
    if r is None:
        return "—"
    return f"{r['class']}（{_d(r['diff_pp'])} pp {_ci(r)}，p = {_p(r['p'])}{_seed(r)}）"


def _flat(r):
    """'diff pp [lo, hi]，p = x，class[，within the seed difference]' (for use inside parentheses)"""
    if r is None:
        return "—"
    return f"{_d(r['diff_pp'])} pp {_ci(r)}，p = {_p(r['p'])}，{r['class']}{_seed(r)}"


REF = {"cf_a2": "U", "ci_u_s43": "U 种子 43", "rl_mate_nat_shf": "v9 种子 42"}


def _row_cmp(r, extra=""):
    if r is None:
        return "— | — | — | —"
    return f"{r['success_a']}/{r['n']} vs {r['success_b']}/{r['n']} | {_d(r['diff_pp'])} {_ci(r)} | {_p(r['p'])} | {r['class']}{extra}"


def _short(g, p):
    return R.MNAME[(g, p)].replace("留出 ", "")


def _lab(m):
    return R.LABEL.get(m, m)


def _sources(N, q):
    s = N["sources"].get(q) or []
    return ["来源：" + "、".join(f"`{x}`" for x in s) + f"（每格 `task_XX.json` 和 `task_XX.layout.json`）；数字在 `numbers.json` 的 `{q}`。", ""]


# ---------------------------------------------------------------------------------------------------------------------


def q1_section(N) -> list[str]:
    best = N["best"]
    ss = N["q1"]["single_seed"]
    names = (("ci_k", "K"), ("ci_l", "L"), ("ci_gl", "GL"))
    L = ["### 问题 1：只换索引，K、L、GL 在留出任务上比 U 高还是低？", ""]
    higher = [n for x, n in names for g, p in R.PRIMARY if (ss[x].get(f"{g}|{p}") or {}).get("class") == "更高"]
    lower = sorted({n for x, n in names for g, p in R.PRIMARY if (ss[x].get(f"{g}|{p}") or {}).get("class") == "更低"},
                   key=lambda n: ["K", "L", "GL"].index(n))
    parts = [f"{n} " + "，".join(f"{_short(g, p)} {_cls(ss[x].get(f'{g}|{p}'))}" for g, p in R.PRIMARY) for x, n in names]
    lead = ("没有一种索引在留出任务的两个主要指标上比 U 高。" if not higher else
            "在至少一个主要指标上比 U 高的：" + "、".join(sorted(set(higher))) + "。")
    if lower:
        lead += "判为更低的：" + "、".join(lower) + "。"
    ans = "**回答**：" + lead + "单种子（种子 42，各自对 U = `cf_a2`）：" + "；".join(parts) + "。"
    if best and N["q1"]["best"]:
        b = N["q1"]["best"]
        pp = []
        for g, p in R.PRIMARY:
            x = b[f"{g}|{p}"]
            if x["pooled"] is not None:
                pp.append(f"{_short(g, p)} {_cls(x['pooled'])}，判定\"{x['verdict']}\"")
        e43 = "、".join(f"{_short(g, p)} {_d(b[f'{g}|{p}']['seed43']['diff_pp'])}" for g, p in R.PRIMARY)
        epo = "、".join(f"{_short(g, p)} {_d(b[f'{g}|{p}']['pooled']['diff_pp'])}" for g, p in R.PRIMARY)
        ans += (f"best = {best.upper()}（第 4.2 节的规则）两个种子合并（400 对）：" + "；".join(pp) + "。"
                f"效应大小：种子 43 的差 {e43} 个百分点，合并的差 {epo} 个百分点。")
    L += [ans, ""]
    L += ["单种子比较（种子 42，各自对 U = `cf_a2`，按（任务，初始状态）配对，双侧精确 McNemar，Newcombe 配对区间）：", "",
          "| 索引 | 指标 | 成功（本 vs U） | 差（百分点）[95% 区间] | p | 类别 |", "|---|---|---|---|---|---|"]
    for x, name in names:
        for g, p in R.PRIMARY:
            r = ss.get(x, {}).get(f"{g}|{p}")
            extra = "（单种子" + _seed(r) + "）"
            L.append(f"| {name} | {R.MNAME[(g, p)]} | {_row_cmp(r, extra)} |")
    L.append("")
    su = N["S_U"]
    L.append("U 的种子差别 S_U（`ci_u_s43` 对 `cf_a2` 的差的绝对值，百分点）：" +
             "，".join(f"{R.MNAME[(g, p)]} {su.get(f'{g}|{p}'):.1f}" if su.get(f"{g}|{p}") is not None else f"{R.MNAME[(g, p)]} —"
                      for g, p in R.METRICS) + "。单种子比较的差的绝对值不超过同一指标的 S_U 时标\"在种子差别以内\"（第 6 节）。")
    L.append("")
    if best:
        sel = N.get("best_selection") or {}
        cands = "，".join(f"{c['index']} {c['none']} + {c['shift10']} = {c['sum']}" for c in sel.get("candidates", []))
        L += [f"best（第 4.2 节：留出 不动 + 挪 10 cm 的成功次数之和最大）：{cands} → **{best.upper()}**（`$CI/outputs/report/best.json`）。"
              f"两个种子合起来（种子 42：`ci_{best}` 对 `cf_a2`；种子 43：`ci_{best}_s43` 对 `ci_u_s43`）：", "",
              "| 指标 | 种子 42 差 | 种子 43 差 | 合并（400 对）差 [95% 区间] | 合并 p | 合并类别 | 判定 |", "|---|---|---|---|---|---|---|"]
        for g, p in R.METRICS:
            b = (N["q1"]["best"] or {}).get(f"{g}|{p}")
            if not b or b["pooled"] is None:
                L.append(f"| {R.MNAME[(g, p)]} | — | — | — | — | — | — |")
                continue
            s42, s43, po = b["seed42"], b["seed43"], b["pooled"]
            L.append(f"| {R.MNAME[(g, p)]} | {_d(s42['diff_pp'])} | {_d(s43['diff_pp'])} | {_d(po['diff_pp'])} {_ci(po)} | "
                     f"{_p(po['p'])} | {po['class']} | {b['verdict']} |")
        L += ["", "\"best 比 U 好\"要合并的差 ≥ +10 个百分点、p < 0.01，并且两个种子各自的差都 > 0；\"比 U 差\"对称（第 6 节）。"
              "效应大小看种子 43 的差和合并的差（best 是在种子 42 上选的，种子 42 的差偏大，不单独当效应大小）。交换格子的合并是 200 对"
              "（O1、O2 各 50 次 × 2 个种子），训练任务的合并也是 200 对。", ""]
    L += _sources(N, "q1")
    return L


def q2_section(N) -> list[str]:
    best = N["best"]
    sh, vr = N["q2"]["shift10"], N["q2"]["vs_ref_paired"]
    U, OPEN, RPH = sh["cf_a2"], sh.get("replay_open"), sh.get("replay_phase")
    L = ["### 问题 2：按阶段对齐以后，模型更依赖还是更少依赖重放示范轨迹？", ""]
    # answer
    old_cls = {x: (vr.get(x, {}).get("old") or {}).get("class") for x in ("ci_l", "ci_gl")}
    if all(c == "没有明显差别" for c in old_cls.values()):
        lead = "按阶段对齐（L、GL）没有测出对重放示范轨迹的依赖有变化。"
    elif all(c == "更高" for c in old_cls.values()):
        lead = "按阶段对齐（L、GL）以后更依赖重放示范轨迹。"
    elif all(c == "更低" for c in old_cls.values()):
        lead = "按阶段对齐（L、GL）以后更少依赖重放示范轨迹。"
    else:
        lead = "L、GL 的结果不一致（见下）。"
    a = [f"挪 10 cm 时第一次合夹爪离老位置更近的比例 " + "，".join(
        f"{_lab(x)} {sh[x]['nearer_old_frac']:.3f}（对 U {_flat(vr[x]['old'])}）" for x in ("ci_l", "ci_gl"))
        + f"；U 是 {U['nearer_old_frac']:.3f}，开环重放 {OPEN['nearer_old_frac']:.3f}，按阶段对齐重放 {RPH['nearer_old_frac']:.3f}"]
    a.append("\"去老位置而失败\"的次数 " + "，".join(
        f"{_lab(x)} {sh[x]['lost_old']}（对 U {_flat(vr[x]['lost_old'])}）" for x in ("ci_l", "ci_gl"))
        + f"；U 是 {U['lost_old']}。这个数只算不动时成功的试验，L 不动时成功得少（{sh['ci_l']['none_success']} 对 "
        f"{U['none_success']}），所以偏小")
    rp = []
    for x in ("ci_l", "ci_gl"):
        r = N["q2"]["vs_replay_phase"].get(x)
        if r is not None:
            rp.append(f"{_lab(x)} {r['success_a']}/{r['n']} 对 {r['success_b']}/{r['n']}，{_cls(r)}，"
                      + ("和用同样对齐规则的纯重放分不出" if r["indistinguishable"] else "不满足\"分不出\""))
    a.append("不动时和用同样对齐规则的纯重放（`replay_phase`）比：" + "；".join(rp))
    d = N["q2"]["d"]
    if d:
        dl = [f"{_lab(m)} {v['dact']['success']}/{v['dact']['n']}（不换 {v['task']['success']}/{v['task']['n']}）"
              for m, v in d.items() if v.get("dact")]
        txt = "示范部分替换 D：只换示范动作以后 " + "，".join(dl)
        if best and d.get(f"ci_{best}", {}).get("vs_U"):
            txt += f"，{best.upper()} 对 U 的同一格 {_cls(d[f'ci_{best}']['vs_U']['dact'])}"
        if best not in ("l", "gl"):
            txt += (f"。D 只在 U 和 best（{best.upper()}）上跑（第 5.2 节），{best.upper()} 不按阶段对齐，所以这一格回答的是 "
                    f"{best.upper()} 对示范动作的依赖，不直接回答 L、GL")
        a.append(txt)
    L += ["**回答**：" + lead + "。".join(a) + "。", ""]
    # tables
    L += ["挪 10 cm（留出 4 个任务）时第一次合夹爪离老位置更近的比例和\"不动时成功、挪了以后去老位置而失败\"的次数：", "",
          "| 模型 | 离老位置更近的比例 | 老 / 新 / 没合 | 去老位置而失败 | 不动时成功 |", "|---|---|---|---|---|"]
    for m, v in sh.items():
        fc = v["first_close"]
        fr = v["nearer_old_frac"]
        L.append(f"| {_lab(m)} | {'—' if fr is None else f'{fr:.3f}'} | {fc.get('old', 0)} / {fc.get('new', 0)} / "
                 f"{fc.get('none', 0)} | {v.get('lost_old')} | {v.get('none_success')} |")
    sui = N["q2"]["S_U_indicator"]
    L += ["", "按（任务，初始状态）配对和参照比（\"离老位置更近\"只算两个模型都合过夹爪的试验；\"去老位置而失败\"算全部 200 个；"
          "差是比例的差，百分点）。U 两个种子在这两个指标上的差：离老位置更近 "
          f"{sui['old']:.1f}、去老位置而失败 {sui['lost_old']:.1f} 个百分点；单种子比较的差不超过它时标\"在种子差别以内\""
          "（v9 + best 用 max(v9 两个种子的差, U 的)）。", "",
          "| 模型（参照） | 离老位置更近：差 [95% 区间]，p，类别 | 去老位置而失败：差 [95% 区间]，p，类别 |", "|---|---|---|"]
    for m, v in vr.items():
        L.append(f"| {_lab(m)}（对 {REF.get(v['ref'], v['ref'])}） | {R.fmt_cmp(v.get('old'))} | {R.fmt_cmp(v.get('lost_old'))} |")
    L += ["", "示范部分替换 D（留出 4 个任务不动，/200；把示范的那一部分换成配对任务（`splits.json` 的 `mismatch`）的 A8 示范）：", "",
          "| 模型 | 本任务示范 | 只换示范动作 | 只换示范图像 |", "|---|---|---|---|"]
    for m, v in d.items():
        L.append(f"| {_lab(m)} | {R.wl(v.get('task'))} | {R.wl(v.get('dact'))} | {R.wl(v.get('dimg'))} |")
        for kind, name in (("dact", "只换动作"), ("dimg", "只换图像")):
            r = v.get(f"vs_own_{kind}")
            if r is not None:
                L.append(f"|  ↳ {name}：对本模型不换 | {R.fmt_cmp(r)} | | |")
        if v.get("vs_U"):
            for kind, name in (("dact", "只换动作"), ("dimg", "只换图像")):
                L.append(f"|  ↳ {name}：对 U 的同一格 | {R.fmt_cmp(v['vs_U'].get(kind))} | | |")
    ds = N["q2"].get("ds_reference")
    if ds:
        L += ["", f"参考：`$DS` 在 S1、S2 原始渲染下测的 U（`{ds['file']}` 的 `closed_loop.cf_a2`）：本任务示范 {ds['task']}/{ds['n']}、"
              f"只换图像 {ds['dimg']}/{ds['n']}、只换动作 {ds['dact']}/{ds['n']}；协议不同（颜色修正），所以本任务在同一协议下重跑了 U 的 D 格子。"]
    L += ["", "L、GL 不动时对用同样对齐规则的纯重放（`replay_phase`）：", ""]
    for x in ("ci_l", "ci_gl"):
        r = N["q2"]["vs_replay_phase"].get(x)
        if r is None:
            L.append(f"- {_lab(x)}：—")
            continue
        L.append(f"- {_lab(x)}：{r['success_a']}/{r['n']} vs {r['success_b']}/{r['n']}，{R.fmt_cmp(r)}；"
                 + ("和用同样对齐规则的纯重放分不出。" if r["indistinguishable"] else "不满足\"分不出\"的条件。"))
    L += ["", "\"分不出\"的条件是 p ≥ 0.05 且差 < 5 个百分点（第 6 节）。这里把\"差 < 5\"按绝对值算，和\"没有明显差别\"的定义一致；"
          "按带符号的差算时（只要求差 < +5）：" + "，".join(
              f"{_lab(x)} " + ("分不出" if (N["q2"]["vs_replay_phase"].get(x) or {}).get("indistinguishable_signed_reading") else "仍不满足")
              for x in ("ci_l", "ci_gl")) + "。", ""]
    L += _sources(N, "q2")
    return L


def q3_section(N) -> list[str]:
    L = ["### 问题 3：对齐信号有多重要？", ""]
    rs = [r for x in ("ci_l", "ci_gl") for a in ("time", "state", "vis") for g, p in R.PRIMARY
          for r in [N["q3"]["vs_phase"].get(x, {}).get(a, {}).get(f"{g}|{p}")] if r is not None]
    ae = N["q3"]["alignment_error"]
    if rs:
        hi_lo = [r for r in rs if r["class"] in ("更高", "更低")]
        within = sum(bool(r.get("within_seed_difference")) for r in rs)
        if not hi_lo:
            lead = (f"L、GL 测试时把对齐信号从 `phase` 换成 `time`、`state` 或 `vis`，{len(rs)} 个比较（2 个模型 × 3 种信号 × 不动 / 挪 10 cm）"
                    f"没有一个判为\"更高\"或\"更低\"，差在 {_d(min(r['diff_pp'] for r in rs))} 到 {_d(max(r['diff_pp'] for r in rs))} "
                    f"个百分点之间，其中 {within} 个在种子差别以内：测试时换对齐信号，成功率没有测出大的变化，训练和测试的对齐信号不一致也没有让成功率明显下降。")
        else:
            lead = ("判为更高或更低的：" + "，".join(f"`{r['a']}` {R.MNAME[tuple(r['metric'].split('|'))]} {_cls(r)}" for r in hi_lo)
                    + f"；其余 {len(rs) - len(hi_lo)} 个比较没有判为更高或更低。")
        parts = []
        for x in ("ci_l", "ci_gl"):
            e = [(a, ae.get(f"{x}|{a}")) for a in ("phase", "time", "state", "vis")]
            e = [(a, v) for a, v in e if v]
            if e:
                parts.append(f"{_lab(x)} " + "、".join(f"{a} {v['median']:.0f} / {v['p90']:.0f}" for a, v in e))
        big = [max(((a, ae[f"{x}|{a}"]) for a in ("phase", "time", "state", "vis") if ae.get(f"{x}|{a}")),
                   key=lambda t: t[1]["median"])[0] for x in ("ci_l", "ci_gl")]
        small = [min(((a, ae[f"{x}|{a}"]) for a in ("phase", "time", "state", "vis") if ae.get(f"{x}|{a}")),
                     key=lambda t: t[1]["median"])[0] for x in ("ci_l", "ci_gl")]
        lead += ("对齐误差 |j − j\\*| 的中位数 / 90% 分位（步）：" + "；".join(parts) + "。"
                 + (f"两个模型上误差最大的都是 `{big[0]}`" if big[0] == big[1] else f"误差最大的：L `{big[0]}`、GL `{big[1]}`")
                 + ("，中位数最小的都是 `" + small[0] + "`" if small[0] == small[1] else f"，中位数最小的：L `{small[0]}`、GL `{small[1]}`")
                 + "。")
        L += ["**回答**：" + lead, ""]
    L += ["L、GL 用 `phase` 训练，测试时换成 `time` / `state` / `vis`（只换推理，不重训），各自对 `phase` 比。这测的是\"训练和测试的"
          "对齐信号不一致时掉多少\"（VICTR 的 Q6），不是哪种信号本身最好；信号本身的好坏看对齐误差：", "",
          "| 模型 | 信号 | 指标 | 成功（换信号 vs phase） | 差 [95% 区间] | p | 类别 |", "|---|---|---|---|---|---|---|"]
    for x in ("ci_l", "ci_gl"):
        for a in ("time", "state", "vis"):
            for g, p in R.PRIMARY:
                r = N["q3"]["vs_phase"].get(x, {}).get(a, {}).get(f"{g}|{p}")
                L.append(f"| {_lab(x)} | {a} | {R.MNAME[(g, p)]} | {_row_cmp(r, _seed(r))} |")
    L += ["", "对齐误差 |j − j\\*|（j\\* = 事后 DTW：末端位置 + 手指开度，起点对起点，成功的回合终点对终点，失败的终点不约束；"
          "留出 4 个任务 × 不动 / 挪 10 cm 的全部推理）：", "", "| 模型 | 信号 | 中位数（步） | 90% 分位（步） | 推理次数 |",
          "|---|---|---|---|---|"]
    for k, v in ae.items():
        x, a = k.split("|")
        if v is None:
            L.append(f"| {_lab(x)} | {a} | — | — | — |")
        else:
            L.append(f"| {_lab(x)} | {a} | {v['median']:.1f} | {v['p90']:.1f} | {v['n']} |")
    L += ["", "按任务（中位数 / 90% 分位，步）：", "", "| 模型 | 信号 | " + " | ".join(f"{p} {k}" for p in ("none", "shift10") for k in D.HELD) + " |",
          "|---|---|" + "---|" * 8]
    for k, v in ae.items():
        if v is None:
            continue
        x, a = k.split("|")
        L.append(f"| {_lab(x)} | {a} | " + " | ".join(
            f"{v['per_cell'][f'{p}|{kk}']['median']:.0f} / {v['per_cell'][f'{p}|{kk}']['p90']:.0f}"
            for p in ("none", "shift10") for kk in D.HELD) + " |")
    L.append("")
    L += _sources(N, "q3")
    return L


def q4_section(N) -> list[str]:
    best = N["best"]
    L = ["### 问题 4：结论在第二个种子和 v9 配方上是否成立？", ""]
    if not best:
        return L + ["best 还没选出。", ""]
    B = best.upper()
    b = N["q1"]["best"]
    same = all(b[f"{g}|{p}"]["seed42"]["class"] == b[f"{g}|{p}"]["seed43"]["class"] for g, p in R.PRIMARY)
    s = ("第二个种子：" + f"{B} 对 U 在种子 43 上（`ci_{best}_s43` 对 `ci_u_s43`）" + "，".join(
        f"{_short(g, p)} {_cls(b[f'{g}|{p}']['seed43'])}" for g, p in R.PRIMARY) + "；种子 42 是 " + "，".join(
        f"{_short(g, p)} {_d(b[f'{g}|{p}']['seed42']['diff_pp'])}（{b[f'{g}|{p}']['seed42']['class']}）" for g, p in R.PRIMARY)
         + "。" + (f"两个种子在两个主要指标上的类别相同，问题 1 对 best（{B}）的结论在第二个种子上成立。" if same else
                  f"两个种子的类别不完全相同，问题 1 对 best（{B}）的结论在第二个种子上不完全成立。")
         + "L、GL 只训了种子 42（第 4.1 节只给 best 训第二个种子），它们的单种子结论没有在第二个种子上检验。")
    q4 = N["q4"]
    prim = "，".join(f"{_short(g, p)} {_cls(q4.get(f'{g}|{p}'))}" for g, p in R.PRIMARY)
    sec = [(g, p, q4.get(f"{g}|{p}")) for g, p in R.SECONDARY]
    sec = [(g, p, r) for g, p, r in sec if r is not None and r["class"] in ("更高", "更低")]
    prim_cls = {q4[f"{g}|{p}"]["class"] for g, p in R.PRIMARY if q4.get(f"{g}|{p}")}
    q1_cls = {b[f"{g}|{p}"]["pooled"]["class"] for g, p in R.PRIMARY}
    v = (f"v9 配方：`ci_v9_{best}`（`rl_mate_nat_shf` 的配方换 {B} 索引）对 v9 种子 42：{prim}。"
         + ("主要指标上的结论和 CF\\* 配方相同（都没有明显差别）。" if prim_cls == q1_cls == {"没有明显差别"} else
            "主要指标上的类别和 CF\\* 配方的合并结论不完全相同。"))
    if sec:
        v += "次要指标里判为更高或更低的：" + "；".join(
            f"{R.MNAME[(g, p)]} {r['success_a']}/{r['n']} 对 {r['success_b']}/{r['n']}，{_cls(r)}"
            + ("" if r.get("within_seed_difference") else f"，超出种子差别（max(v9 的种子差, S_U) = {r['seed_limit_pp']:.1f} 个百分点）")
            for g, p, r in sec) + "。"
    L += ["**回答**：" + s + v, ""]
    L += ["第二个种子的逐项数字见问题 1 的合并表（种子 43 的差一列）和第 4 节的配对比较表。", ""]
    t9 = N["tables"]["rl_mate_nat_shf"]
    sd = N["v9_seed_diff"]
    L += [f"v9（`rl_mate_nat_shf`）换 best 索引（`ci_v9_{best}`）对 v9 种子 42（留出 不动 {t9['held|none']['success']}、"
          f"挪 10 cm {t9['held|shift10']['success']}、交换 {t9['held|swap']['success']}）：", "",
          "| 指标 | 成功（v9+best vs v9） | 差 [95% 区间] | p | 类别 |", "|---|---|---|---|---|"]
    for g, p in R.METRICS:
        r = q4.get(f"{g}|{p}")
        extra = "（在种子差别以内）" if r and r.get("within_seed_difference") else ""
        L.append(f"| {R.MNAME[(g, p)]} | {_row_cmp(r, extra)} |")
    L += ["", f"v9 两个种子在不动、挪 10 cm、交换上分别差 {sd['held|none']['count']}、{sd['held|shift10']['count']}、"
          f"{sd['held|swap']['count']} 次（`$RL/outputs/eval/rl_mate_nat_shf*/`）；差的绝对值不超过 max(v9 的种子差, S_U) 时标\"在种子差别以内\"。", ""]
    L += _sources(N, "q4")
    return L


def q5_section(N) -> list[str]:
    best = N["best"]
    q5 = N["q5"]
    L = ["### 问题 5：主模型要不要换索引，论文里怎么写", ""]
    if q5 is None:
        return L + ["还不能回答（缺第 2、3 轮的结果）。", ""]
    B = best.upper()
    b = N["q1"]["best"]
    if q5["switch_index"]:
        ans = (f"**回答**：建议主模型换成 {B} 索引：问题 1 合并以后在 "
               + "、".join(R.MNAME[tuple(k.split("|"))] for k in q5["higher_metrics"]) + " 上是\"更高\"。")
    else:
        ans = (f"**回答**：不建议主模型换索引。问题 1 合并以后（best = {B}）没有\"更高\"：" + "，".join(
            f"{_short(g, p)} {_cls(b[f'{g}|{p}']['pooled'])}" for g, p in R.PRIMARY) + "。")
    nb = q5["not_bottleneck"]
    if all(nb.values()):
        ans += ("论文里可以写\"示范放哪一段不是瓶颈\"：合并比较的 95% 区间上限 " + "、".join(
            f"{_short(*k.split('|'))} {u:+.1f}" for k, u in q5["pooled_ci_upper_pp"].items()) + " 个百分点，都 < +10，排除了 10 个百分点以上的提升。")
    L += [ans, ""]
    for k, u in q5["pooled_ci_upper_pp"].items():
        name = R.MNAME[tuple(k.split("|"))]
        if nb[k]:
            L.append(f"- {name}：合并比较的 95% 区间上限 {u:+.1f} 个百分点 < +10，可以写\"示范放哪一段不是瓶颈\"（排除了 10 个百分点以上的提升）。")
        else:
            L.append(f"- {name}：没有测出提升，但排除不了 {u:.1f} 个百分点以内的提升（合并比较的 95% 区间上限）。")
    L.append("")
    if not q5["switch_index"] and all(nb.values()):
        ss = N["q1"]["single_seed"]
        po = {k: b[k]["pooled"] for k in ("held|none", "held|shift10")}
        sent = (f"建议的写法：在我们的模型和评测协议下（每个任务 1 条示范，留出 4 个任务各 50 次），只改示范里取哪几帧、哪几步，"
                f"不会提高留出任务的成功率。按夹爪事件取关键帧（K）两个种子合并的差是 {_d(po['held|none']['diff_pp'])} 个百分点"
                f"（95% 区间 {po['held|none']['ci_pp'][0]:+.1f} 到 {po['held|none']['ci_pp'][1]:+.1f}，不动）和 "
                f"{_d(po['held|shift10']['diff_pp'])} 个百分点（{po['held|shift10']['ci_pp'][0]:+.1f} 到 "
                f"{po['held|shift10']['ci_pp'][1]:+.1f}，挪 10 cm）；只放当前阶段附近的局部窗口（L，单种子）"
                f"{_d(ss['ci_l']['held|none']['diff_pp'])} / {_d(ss['ci_l']['held|shift10']['diff_pp'])}"
                f"（{ss['ci_l']['held|none']['class']} / {ss['ci_l']['held|shift10']['class']}）；均匀加局部窗口（GL，单种子）"
                f"{_d(ss['ci_gl']['held|none']['diff_pp'])} / {_d(ss['ci_gl']['held|shift10']['diff_pp'])}"
                f"（{ss['ci_gl']['held|none']['class']} / {ss['ci_gl']['held|shift10']['class']}）。示范放哪一段不是瓶颈。")
        if best != "k":
            sent = sent.replace("按夹爪事件取关键帧（K）", f"best（{B}）")
        L += [sent, "",
              "这句话的范围：1 条示范、按夹爪事件的规则对齐、LIBERO 的 4 个留出任务；VICTR、ICI-VLA 用的多条示范的库、学出来的进度估计器和"
              "跨任务检索不在本任务里（第 10 节），不能用本任务的结果去否定它们。", ""]
    L += _sources(N, "q5")
    return L


def section_index(N, figs) -> list[str]:
    d = N["index_figure"]
    L = ["## 2. 索引示意", "",
         f"O1 的 A8 示范（LeRobot {d['lerobot_episode']}，{d['length']} 步，分段边界 {d['bounds']}）上四种索引在 t = "
         + "、".join(str(t) for t in F.INDEX_TIMES) + " 时取的帧（缩略图）和步（下方条带）。U、K 是静态的，每个时刻都一样；"
         "L、GL 的 j 用这条示范喂给自己时的阶段对齐。", "", f"![索引示意]({figs['index']})", "",
         "| 索引 | t | j | 图像帧 | 状态、动作的步 |", "|---|---|---|---|---|"]
    n = d["length"]
    for r in d["rows"]:
        st = r["steps"]
        out = sum(1 for s in st if s < 0 or s > n - 1)
        if r["index"] in ("U", "K"):
            sdesc = f"{len(st)} 步，{min(st)}–{max(st)} 均匀"
        elif r["index"] == "L":
            sdesc = f"{len(st)} 步，{min(st)} … {max(st)} 连续，超出示范两端的 {out} 步按规则填充"
        else:
            w = st[128:]
            wout = sum(1 for s in w if s < 0 or s > n - 1)
            sdesc = f"{len(st)} 步：U 的 128 步 + {min(w)} … {max(w)} 连续的 {len(w)} 步（超出两端的 {wout} 步按规则填充）"
        L.append(f"| {r['index']} | {'—' if r['t'] is None else r['t']} | {'—' if r['j'] is None else r['j']} | "
                 f"{', '.join(map(str, r['frames']))} | {sdesc} |")
    L += ["", "帧号小于 0 或大于 L − 1 的位置用端点那一帧（图里写成 a→b）。", ""]
    return L


def section_g22(N) -> list[str]:
    best = N["best"]
    models = ["cf_a2", "ci_u_s43", "ci_k", "ci_l", "ci_gl"] + ([f"ci_{best}_s43", f"ci_v9_{best}"] if best else []) + \
             ["replay_phase"] + R.EXISTING
    L = ["## 3. G22 总表", "", "每格：成功数 / 试验数 [Wilson 95% 区间]。留出 = S1 S2 O1 O2（交换只有 O1 O2），训练 = TO1 TO2。"
         "已有模型的数来自 `$LT/outputs/eval/` 和 `$RL/outputs/eval/`（第 1.3 节）；B1、track_oracle 没有训练任务的格子。", "",
         "| 模型 | " + " | ".join(R.MNAME[m] for m in R.TABLE_ORDER) + " | 来源 |", "|---|" + "---|" * (len(R.TABLE_ORDER) + 1)]
    for m in models:
        t = N["tables"].get(m, {})
        if not t:
            continue
        L.append(f"| {_lab(m)} | " + " | ".join(R.wl(t.get(f"{g}|{p}")) for g, p in R.TABLE_ORDER) + f" | `{R.rel(D.root_of(m) / m)}/` |")
    L += ["", "按任务（成功数 /50）：", "", "| 模型 | 扰动 | S1 | S2 | O1 | O2 | TO1 | TO2 |", "|---|---|---|---|---|---|---|---|"]
    for m in models:
        t = N["tables"].get(m, {})
        if not t:
            continue
        for p in D.PERTURBS:
            per = {}
            for g in ("held", "train"):
                x = t.get(f"{g}|{p}")
                if x:
                    per.update(x["per_task"])
            if per:
                L.append(f"| {_lab(m)} | {p} | " + " | ".join(str(per.get(k, "—")) for k in D.HELD + D.TRAIN) + " |")
    L.append("")
    return L


def section_compare(N) -> list[str]:
    L = ["## 4. 和 U 的配对比较（第 6 节的类别）", "",
         "每格：差（百分点）[Newcombe 95% 区间]，精确 McNemar p，类别。本任务种子 42 的模型对 U（`cf_a2`）；种子 43 的对 `ci_u_s43`；"
         "v9 + best 对 v9 种子 42。\"种子差别内\"：单种子比较的差的绝对值不超过 S_U（v9 + best 用 max(v9 的种子差, S_U)）。"
         "`ci_u_s43` 对 `cf_a2` 这一行就是 S_U 本身，不标。", "",
         "| 模型 | " + " | ".join(R.MNAME[m] for m in R.TABLE_ORDER) + " |", "|---|" + "---|" * len(R.TABLE_ORDER)]
    for row in N["pairwise"]:
        cells = []
        for m in R.TABLE_ORDER:
            r = row["metrics"].get(f"{m[0]}|{m[1]}")
            cells.append("—" if r is None else f"{_d(r['diff_pp'])} {_ci(r)} p={_p(r['p'])} {r['class']}"
                         + ("，种子差别内" if r.get("within_seed_difference") else ""))
        L.append(f"| {_lab(row['a'])} 对 {REF.get(row['b'], _lab(row['b']))} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def section_time(N, figs) -> list[str]:
    L = ["## 6. 训练和推理用时", "",
         "| 运行 | 每步秒数（第 1000–19999 步） | 进度条最后一步 | 第 0 步 loss | 第 19000–19999 步的平均 loss | 最后记录的 loss | 日志 |",
         "|---|---|---|---|---|---|---|"]
    for n, v in list(N["training"].items()) + [(f"{k}（参考，只读）", v) for k, v in N["training_reference"].items()]:
        if v:
            last = v["losses"][-1][1] if v["losses"] else None
            lm = v.get("loss_mean_19000_19999")
            L.append(f"| {n} | {v['s_per_step_1000_19999']} | {v['last_step']} | {v.get('loss_step0')} | "
                     f"{'—' if lm is None else f'{lm:.4f}'} | {last} | `{v['log']}` |")
    L.append("")
    if N.get("gl_vs_l_step_time_pct") is not None:
        tr = N["training"]
        nan = sum((v or {}).get("loss_nan", 0) for v in tr.values())
        lm = {n: v["loss_mean_19000_19999"] for n, v in list(tr.items()) + list(N["training_reference"].items())
              if v and v.get("loss_mean_19000_19999") is not None}
        dyn = {n: x for n, x in lm.items() if n in ("ci_l", "ci_gl")}
        rest = [x for n, x in lm.items() if n not in dyn]
        txt = (f"GL 每步比 L 慢 {N['gl_vs_l_step_time_pct']:.0f}%（示范帧多 50%）。每个训练都训完了第 19999 步（检查点 "
               f"`$CI/outputs/checkpoints/<配置>/<exp>/19999`），记录的 loss 和梯度范数里 NaN / inf {nan} 个；训练期间没有跑评测。")
        if dyn and rest:
            txt += ("第 19000–19999 步的平均 loss：" + "、".join(f"{_lab(n)} {x:.4f}" for n, x in dyn.items())
                    + f"，其余运行（含两个参考）{min(rest):.4f}–{max(rest):.4f}：动态索引的训练 loss 收敛得高一些。")
        L += [txt, ""]
    if figs.get("loss"):
        L += [f"![loss]({figs['loss']})", ""]
    L += ["推理延迟（每次推理；不含每个试验的第一次推理）。评测格子里（留出 4 个任务不动）：L、GL 每次推理按 j 重取示范、重算示范缓存（`cache_ms`，"
          "含在 `infer_ms` 里）；U、K 每个任务算一次。除第一行（G2）以外都是评测流水线里的格子，每卡最多 3 个用模型的进程；G2 在 M1 和 G1、"
          "`replay_phase` 一起跑，每卡只有 1 个用模型的进程，负载更轻：", "",
          "| 模型 | 中位数 ms | 90% 分位 ms | 缓存重算中位数 ms | 推理次数 |", "|---|---|---|---|---|"]
    for m, v in N["latency"].items():
        if v:
            L.append(f"| {_lab(m)}（`{m}`） | {v['infer_ms_median']:.0f} | {v['infer_ms_p90']:.0f} | "
                     f"{'—' if v['cache_ms_median'] is None else round(v['cache_ms_median'])} | {v['n']} |")
    sm = N.get("latency_smoke") or {}
    if sm:
        L += ["", "M1 冒烟的闭环（`$CI/outputs/smoke/eval/`：300 步的检查点，TO1 不动 3 次，每卡 1 个进程）：静态和动态索引的延迟：", "",
              "| 配置 | 索引 | 动态 | 中位数 ms | 缓存重算中位数 ms | 推理次数 |", "|---|---|---|---|---|---|"]
        order = ["ci_u", "ci_k", "ci_l", "ci_gl", "ci_v9_k", "ci_v9_l", "ci_v9_gl"]
        for m, v in sorted(sm.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99):
            L.append(f"| `{m}` | {v['index']} | {'是' if v['dynamic'] else '否'} | {v['infer_ms_median']:.1f} | "
                     f"{'—' if v['cache_ms_median'] is None else round(v['cache_ms_median'])} | {v['n']} |")
    L.append("")
    return L


def section_fixes(N) -> list[str]:
    L = ["## 8. 门槛、砍掉的格子和修过的 bug", ""]
    g = N.get("gates") or {}
    for name, desc in (("G1", "`cf_a2` + 原来的 `ContextFlowPolicy`"), ("G2", "`cf_a2` + `CtxIndexPolicy`（索引 U，每次推理重算示范缓存）")):
        x = g.get(name)
        if x:
            L.append(f"- 门槛 {name}（{desc}，留出 4 个任务不动）：{x['success']}/{x['trials']}，和 `$LT/outputs/eval/cf_a2/none/`"
                     f"（{x['success_ref']}/{x['trials']}）的 {x['trials']} 次逐次比成功与否和步数，不同 {len(x['different'])} 次"
                     f"（报告脚本从 `$CI/outputs/eval/{'g1' if name == 'G1' else 'g2'}_cf_a2/none/` 重新比）。")
    L += F.cuts_and_fixes(N)
    L.append("")
    return L


def render(N) -> str:
    figs = F.make_all(N)
    paths = "，".join(f"`{k}` = `{v}`" for k, v in N["paths"].items() if k != "$ZW")
    L = ["# 示范里放哪一段：上下文索引的对比（ctx_index）", "",
         f"由 `$CI/scripts/make_report.py` 从结果文件生成（{N['time_utc']} UTC）。所有数字也在 `numbers.json`。协议：layout_test 的 "
         "`layout_eval`（tag `layout_m1`），50 个初始状态（0–49）、seed 7、每 5 步推理、颜色修正、给指令、A8 示范；代码 `$CI/code` tag `ci_m1`。"
         f"路径：{paths}。", "",
         "四种索引（第 3.1 节）：U = ContextFlow 的均匀取帧（CF\\*）；K = 按夹爪事件取 8 个关键帧；L = 只放当前阶段附近的局部窗口，"
         "每次推理按对齐位置 j 重取；GL = U 的全部再加一个局部窗口。j 由夹爪阶段对齐（`phase`，第 3.2 节）给出。"
         "差值都是本模型减参照，单位百分点（pp）。", "",
         "## 1. 第 0 节的 5 个问题", ""]
    L += q1_section(N) + q2_section(N) + q3_section(N) + q4_section(N) + q5_section(N)
    L += section_index(N, figs)
    L += section_g22(N)
    L += section_compare(N)
    L += ["## 5. 对齐的 j–t 曲线", "", "几个回合每次推理的 j（策略用的）和事后 DTW 的 j\\*；红线是示范的分段边界，虚线是 j = t。"
          "对齐误差的表在问题 3。", "", f"![j-t]({figs['jt']})" if figs.get("jt") else "（还没有 L / GL 的结果）", ""]
    L += section_time(N, figs)
    L += ["## 7. 和两篇论文不同的做法", "",
          "- VICTR 每个任务有 10 条示范的块级库、用学出来的进度估计器（IC-VFE）检索、只放 1 个块（3 路图像 + 状态 + 该块的 FAST 动作）；"
          "本任务只有 1 条示范（A8），按夹爪事件的规则对齐（`phase`），放的是窗口（L：8 帧 / 128 步；GL：再加 U 的全部）。",
          "- VICTR 训练时按真值进度选块，测试时按估计的进度选；本任务训练和测试都用同一个对齐函数（训练加 ±8 步抖动），测试时换信号是消融（R）。",
          "- ICI-VLA 从约 14 万段的库里按子任务检索 3 段 25 步的短示范；本任务不检索，示范固定是该任务的 A8 回合。",
          "- 两篇都在各自的模型上报告；本任务的结构、数据、训练步数、示范 token 数（128）都和 CF\\* 相同，只换索引。", ""]
    L += section_fixes(N)
    return "\n".join(L) + "\n"
