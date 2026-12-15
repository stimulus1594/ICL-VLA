"""Markdown of the M5 report from numbers.json (make_report.py). Conclusions follow GOAL.md section 11's rules
mechanically (classes from scripts/ci_stats.py; "stably better" only with both seeds positive and the pooled class
"更高"); notes.md (optional) adds the descriptive remarks written after reading the results."""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
PL = {"none": "原布局", "shift5": "移动5cm", "shift10": "移动10cm", "swap": "物体交换", "train": "训练抽查（原布局）"}
CLS = {"更高": "更高", "更低": "更低", "没有明显差别": "未测出明显差别", "不确定": "不确定"}
LIBN = {"L0": "L0（无本任务示范）", "L1": "L1（一条）", "L10": "L10（十条）", "support_only": "support_only（只有那一条）"}


def f(r):
    if not r or not r.get("n"):
        return "—"
    return f"{r['k']}/{r['n']}（{r['pct']:.1f}%）"


def d(c, key="diff_pp"):
    return "—" if not c or key not in c else f"{c[key]:+.2f}"


def ci(c):
    return "—" if not c or "ci_pp" not in c else f"[{c['ci_pp'][0]:+.1f}, {c['ci_pp'][1]:+.1f}]"


def p_(c):
    return "—" if not c or "p" not in c else f"{c['p']:.3g}"


def cls(c):
    return "—" if not c or "class" not in c else CLS.get(c["class"], str(c["class"]))


def notes():
    p = os.path.join(HERE, "notes.md")
    if not os.path.exists(p):
        return {}
    out, cur = {}, None
    for line in open(p):
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = ""
        elif cur:
            out[cur] += line
    return {k: v.strip() for k, v in out.items()}


def cmp_rows(R, pairs):
    lines = ["| 比较 | 指标 | 种子42 差 | 种子43 差 | 合并差 [95%配对区间] | 合并 p | 只A / 只B（合并） | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, key in pairs:
        c = R["compare"].get(key)
        if not c:
            continue
        pc = c.get("pooled")
        metric = key.rsplit("_", 1)[1]
        lines.append(f"| {name} | {PL.get(metric, metric)} | {d(c.get('seed42'))} | {d(c.get('seed43'))} | {d(pc)} {ci(pc)} | "
                     f"{p_(pc)} | {pc['only_a'] if pc else '—'} / {pc['only_b'] if pc else '—'} | {cls(pc)} |")
    return "\n".join(lines)


def verdict(R, other):
    """Section 11 wording for K against `other` on the two primary metrics."""
    out = []
    for m in ("none", "shift10"):
        c = R["compare"].get(f"K_vs_{other}_{m}", {})
        pc = c.get("pooled")
        if not pc:
            out.append(f"{PL[m]}：无数据")
            continue
        both = c.get("both_seeds_positive")
        out.append(f"{PL[m]} K−{other} 合并 {pc['diff_pp']:+.2f}pp {ci(pc)}，p={pc['p']:.3g}，判定"
                   f"「{cls(pc)}」（种子42 {d(c.get('seed42'))}、种子43 {d(c.get('seed43'))}，两种子同为正：{'是' if both else '否'}）")
    return "；".join(out)


def stable_better(R, other):
    ok = True
    for m in ("none", "shift10"):
        c = R["compare"].get(f"K_vs_{other}_{m}", {})
        ok &= bool(c.get("both_seeds_positive")) and c.get("pooled", {}).get("class") == "更高"
    return ok


def write(N) -> str:
    R = N["results"]
    nt = notes()
    fp = N["frozen_plan"]
    m1 = N["m1"]
    pr = N["probe"]["rules"]
    L = []
    a = L.append
    a("# π0.5 的阶段条件示范检索库：已知阶段下的 B / G / R / K 对照（oracle_stage）")
    a("")
    a(f"执行机器 `{N['host']['hostname']}`（指定机 5sc59 的 worker），8 × H20，驱动 CUDA {N['host']['cuda_driver']}。"
      f"计划在任何闭环 val 之前冻结（{fp['frozen_utc']} UTC）：{fp['train']['steps']} 步训练，评测一律用第 {fp['train']['final_step']} 步检查点。"
      "本报告的全部数字都来自本任务的新训练和新评测，旧 CF*、ctx_index、ICI-VLA 的分数只作参照。")
    a("")
    a("**本文中的 K 指“同阶段相似度检索 top-3”的模型，与 ctx_index 里“K = 关键帧取样”的代号无关。** "
      "所有闭环结果都在 `oracle_stage`（模拟器辅助的已知阶段）条件下得到，不是自主阶段识别成绩。")
    a("")
    # ------------------------------------------------------------------ conclusions
    a("## 主要结论")
    a("")
    for other, label in (("R", "K 对 R（是否需要相似度排序，而不只是同阶段示范）"), ("G", "K 对 G（是否优于相同划分的全局示范）"),
                         ("B", "K 对 B（是否超过相同阶段提示、不看示范的模型）")):
        a(f"- **{label}**：{verdict(R, other)}。")
    sb = {o: stable_better(R, o) for o in "RGB"}
    if sb["G"]:
        a("- 按第 11 节门槛，可以写“索引库方案在这四个任务上稳定优于当前全局示范”，同时见上面与 R、B 的比较。")
    else:
        a("- 按第 11 节门槛，**不能**写“索引库方案稳定优于当前全局示范”（需要两个种子都为正且合并判定为“更高”）。")
    if sb["B"] and not sb["R"]:
        a("- K 高于 B 但没有稳定高于 R：结论是“阶段条件示范有益，尚未测出相似度排序的额外收益”。")
    if nt.get("主要结论"):
        a(nt["主要结论"])
    a("")
    # ------------------------------------------------------------------ setup
    a("## 1. 做了什么：全局示范与索引库")
    a("")
    a("![全局示范与阶段条件索引库的流程](figures/flow.png)")
    a("")
    a("| 代号 | 上下文 | 训练时 | 部署时（每 5 步一次查询） |")
    a("|---|---|---|---|")
    a("| B `psr_b` | 无示范；提示含相同的当前子任务 | 3 个槽全空、示范块全屏蔽 | 同训练 |")
    a("| G `psr_g` | CF* 的整条示范：8 帧 × 2 相机、128 步状态/动作 | 本任务 library 回合中按样本种子抽一条 | 允许库中本任务回合号最小的一条；L0 无本任务示范 → 全屏蔽 |")
    a("| R `psr_r` | 同阶段候选中随机 3 段微示范 | 每个查询预先抽定 | 每次查询重新抽（种子 = 任务、初始状态、查询序号） |")
    a("| K `psr_k` | 同阶段候选中冻结 RD-Encoder 余弦 top-3 | 每个查询预先检索 | 每次查询用当前观测重新编码、重新检索 |")
    a("")
    pdif = N["param_diff"]
    a(f"四个模型共用 π0.5 连续流匹配动作头（50 步动作块、10 步积分、执行前 5 步）、连续状态 token、动作专家 LoRA、可训练 SigLIP、"
      f"随机初始化的上下文专家，都从 pi05_base 按同一规则初始化，提示一律为 `Task: <指令>\\nSubtask: <子任务>`，loss 只算前 7 维。"
      f"R、K、B 的参数逐个同路径同形（{pdif['total_params']['K']:,} 个），同一种子初始化逐位相同；"
      f"G 多三张位置表（{pdif['total_params']['G'] - pdif['total_params']['K']:,} 个参数之差：图像 8 帧、状态/动作各 128 步的位置），"
      "微示范布局改为槽号（3）与动作的段内步号（0–24），所以第 1 段第 24 步之后接的是第 2 段第 0 步。两种布局都输出 128 个示范 token；"
      "空槽在压缩器的 cross-attention 里按 key mask 屏蔽，没有有效槽时整个示范块由 `demo_mask` 屏蔽。")
    a("")
    tr = fp["train"]
    a(f"训练：policy 划分的 {N['counts']['policy']['frames']:,} 个查询帧，四个模型读同一个查询数组（sha256 "
      f"`{N['policy_retrieval']['queries_sha256'][:16]}…`），同一种子的四个模型每步的目标帧、目标动作、噪声相同；"
      f"S = {tr['steps']}、batch 32、4 卡 FSDP、cosine（warmup {tr['schedule']['warmup']}、峰值 2.5e-5、末值 2.5e-6）、无 EMA；"
      f"种子 42 与 43 各训练四个模型，共 8 次。评测一律用第 {tr['final_step']} 步。")
    a("")
    # ------------------------------------------------------------------ data
    c = N["counts"]
    a("## 2. 数据划分、阶段与片段")
    a("")
    a("![划分与一条真实回合的阶段区间、库条目](figures/splits.png)")
    a("")
    a("| 划分 | 回合 | 帧 | 用途 |")
    a("|---|---|---|---|")
    for s, use in (("library", "支持库、库条目编码、训练统计量"), ("retrieval_probe", "只作离线检索探针"), ("val", "离线诊断"),
                   ("policy", "四种策略的训练查询、统计量"), ("held_out", "最终诊断（S1/S2/O1/O2），不进入训练")):
        a(f"| {s} | {c[s]['episodes']} | {c[s]['frames']:,} | {use} |")
    a("")
    fm = N["framemap"]
    a(f"与任务书参考值（library 360 / 61,645 帧，policy 904 / 146,036 帧，留出 177 条）完全相同。LeRobot 与原 HDF5 的帧对应："
      f"按 OpenVLA 重新生成数据时的 no-op 规则从 HDF5 动作复现保留帧索引，{fm['methods'].get('noop_rule', 0)}/{fm['num_episodes']} 条回合长度一致、"
      f"保留动作与 LeRobot 动作逐值相同（最大差 {fm['action_max_abs_diff']}），覆盖 {fm['coverage_frames']:,}/{fm['total_frames']:,} 帧；"
      f"{fm['episodes_with_noops']} 条回合共去掉 {fm['noops_total']} 个 no-op。没有用归一化时间映射。")
    a("")
    lib = N["library"]
    a(f"阶段由同一个因果状态机给出（`psr_stage_v1`）：GRASP 要求合夹爪指令且对应抓取信号连续 3 步，PLACE / OPEN / CLOSE / TURN_ON 要求对应谓词连续 3 步，"
      f"持有物体后抓取信号连续 10 步消失且目标未达成则回退 GRASP；离线读示范的逐帧仿真状态，闭环读每个 env.step 后的仿真。"
      f"每个阶段区间从起点起每 5 帧建一个入口，记起始两图、起始状态和随后 25 步动作：训练库 {lib['num_library']:,} 条，"
      f"留出支持 {lib['num_support']:,} 条；跨阶段边界 {lib['crosses_boundary_library']:,} 条、末尾不足 25 步 {lib['short_library']:,} 条。")
    a("")
    a("固定样例（每套件 task_index 最小的 5 个训练任务的 library 第 0 条回合，共 20 条，全部在 `outputs/m1/figures/`）。"
      "下图是 TO1 的回合 807 和 libero_10 task 0 的回合 0：动作、夹爪指令、抓取/目标/可动信号，两种来源的阶段条带和转换帧号，虚线为旧离线标签。")
    a("")
    a("![TO1 回合 807 的信号与阶段](figures/stage_example.png)")
    a("")
    a("![转换前后的顶部画面](figures/boundary_example.png)")
    a("")
    a("![两物体任务（libero_10 task 0）的阶段](figures/stage_example_multi.png)")
    a("")
    # ------------------------------------------------------------------ query
    q = N["method"]["query_example"]
    a("## 3. 一个真实查询和它的 top-3")
    a("")
    a(f"按固定规则选：TO2 的 policy 回合 {q['episode']}，第一次 GRASP→PLACE 转换（第 {q['switch']} 帧）前 10 帧，即第 {q['frame']} 帧；"
      f"子任务 “{q['subtask']}”。K 的 top-3 来自（任务, 回合, 起始帧）{q['K_src']}，余弦 {[round(x, 3) for x in q['K_sims']]}；"
      f"R 抽到 {q['R_src']}。")
    a("")
    a("![真实查询及 K 的 top-3、R 的 3 段](figures/query.png)")
    a("")
    # ------------------------------------------------------------------ pool
    pool = N["method"]["o1_grasp_pool"]
    a("## 4. 已知阶段如何改变候选池")
    a("")
    a("![候选池](figures/pool.png)")
    a("")
    a(f"主检索只按 stage_type 硬过滤，不按 task_id 过滤：O1 的 GRASP 查询在 L0 有 {pool['L0']['total']:,} 个候选（本任务 0 个），"
      f"L1 {pool['L1']['total']:,} 个（本任务 {pool['L1']['target_task']} 个），L10 {pool['L10']['total']:,} 个（本任务 {pool['L10']['target_task']} 个），"
      f"support_only 只有本任务的 {pool['support_only (1)']['total']} 个。所以“同阶段命中 100%”只说明过滤器正确，不是编码器质量证据。")
    a("")
    # ------------------------------------------------------------------ probe
    a("## 5. 库规模、候选数量、目标任务命中与随机对照")
    a("")
    a("![离线探针](figures/probe.png)")
    a("")
    a("| 规则（离线探针，训练库） | top-1 同任务 | 同任务同 slot | top-1 DTW | 夹爪事件一致 | top-3 有两段同回合 |")
    a("|---|---|---|---|---|---|")
    for k, lab in (("K", "K 同阶段 top-3"), ("R", "R 同阶段随机"), ("K_nofilter", "K 不过滤"), ("R_nofilter", "R 不过滤"), ("K_task", "K 限本任务")):
        x = pr[k]
        a(f"| {lab} | {100 * x['same_task_top1']:.1f}% | {100 * x['same_task_slot_top1']:.1f}% | {x['dtw_top1_mean']:.3f} | "
          f"{100 * x['gripper_agree_top1']:.1f}% | {100 * x['near_duplicate_pairs_same_episode']:.1f}% |")
    a("")
    o = N["probe"]["oracle_own_task_same_stage_dtw_subsample"]
    a(f"查询是 retrieval_probe + val 的 {N['probe']['num_queries']:,} 帧。DTW 是 25 步末端轨迹的事后参照（固定 2,000 个子样本里，本任务同阶段最好的条目平均 {o['mean']:.3f}），"
      "不是语义阶段误差。K 与“限本任务”的 K 几乎相同，说明编码器在跨任务库里基本先选对任务；K 高于 R 首先来自挑对任务，不能直接解释为阶段内更精细的对齐。")
    a("")
    rt = R["retrieval"]
    a("闭环里实际检索到的内容（每次查询的记录）：")
    a("")
    a("| 模型 / 库 | 每次刷新 | 检索段来自目标任务 | top-1 来自目标任务 | 来自支持回合 | 同阶段 | 相邻查询 ID 改变 | 全部 top-1 来自目标任务的回合 / 其中失败 |")
    a("|---|---|---|---|---|---|---|---|")
    for k, x in sorted(rt.items()):
        a(f"| {k} | {100 * (x['refresh_rate'] or 0):.1f}% | {pct100(x['retrieved_same_task'])} | {pct100(x['retrieved_top1_same_task'])} | "
          f"{pct100(x['retrieved_support'])} | {pct100(x['retrieved_stage_match'])} | {pct100(x['changed_ids_rate'])} | "
          f"{x['trials_all_top1_target_task']} / {pct100(x['failure_rate_given_all_top1_target_task'])} |")
    a("")
    # ------------------------------------------------------------------ main
    a("## 6. 主结果：四个留出任务，两个训练种子")
    a("")
    a("![主结果](figures/main.png)")
    a("")
    a("| 模型 | 种子 | 原布局 /200 | 移动5cm /200 | 移动10cm /200 | 交换 /100 |")
    a("|---|---|---|---|---|---|")
    for m in "BGRK":
        for s in (42, 43, "pooled"):
            key = f"{m}_s{s}" if s != "pooled" else f"{m}_pooled"
            a(f"| {m} | {s if s != 'pooled' else '合并'} | " + " | ".join(f(R["main"].get(f"{key}_{p}")) for p in ("none", "shift5", "shift10", "swap")) + " |")
    a("")
    a("B 无示范；G/R/K 为 L1。主指标预先指定为原布局与移动 10cm；交换和训练抽查是关键次要指标。")
    a("")
    a("![配对效应](figures/effects.png)")
    a("")
    pairs = []
    for o_ in "RGB":
        for p in ("none", "shift10", "shift5", "swap", "train"):
            pairs.append((f"K − {o_}", f"K_vs_{o_}_{p}"))
    a(cmp_rows(R, pairs))
    a("")
    a("差值单位为百分点；配对单位是（任务, 扰动, 初始状态），合并时两个种子的配对并在一起；p 为双侧精确 McNemar；区间为 Newcombe 配对区间。"
      "判定：差 ≥ +10pp 且 p < 0.01 为更高；≤ −10pp 且 p < 0.01 为更低；|差| < 5pp 且 p ≥ 0.05 为未测出明显差别；其余不确定。")
    a("")
    a("其他配对（参照）：")
    a("")
    a(cmp_rows(R, [("R − B", "R_vs_B_none"), ("R − B", "R_vs_B_shift10"), ("G − B", "G_vs_B_none"), ("G − B", "G_vs_B_shift10"),
                   ("R − G", "R_vs_G_none"), ("R − G", "R_vs_G_shift10")]))
    a("")
    a("按任务（每格 /50）：")
    a("")
    a("| 模型 | 种子 | 扰动 | S1 | S2 | O1 | O2 |")
    a("|---|---|---|---|---|---|---|")
    for m in "BGRK":
        for s in (42, 43):
            for p in ("none", "shift5", "shift10", "swap"):
                cells = [R["per_task"].get(f"{m}_s{s}_{p}_{t}") for t in ("S1", "S2", "O1", "O2")]
                if any(cells):
                    a(f"| {m} | {s} | {PL[p]} | " + " | ".join(f(x) for x in cells) + " |")
    a("")
    # ------------------------------------------------------------------ train check
    a("## 7. 训练任务抽查（TS1、TS2、TO1、TO2 原布局，各 50 次）")
    a("")
    a("| 模型 | 种子42 | 种子43 | TS1 | TS2 | TO1 | TO2（种子42 / 43） |")
    a("|---|---|---|---|---|---|---|")
    for m in "BGRK":
        tc = R["train_check"]
        per = " | ".join(f"{tc.get(f'{m}_s42_{t}', {}).get('k', '—')} / {tc.get(f'{m}_s43_{t}', {}).get('k', '—')}" for t in ("TS1", "TS2", "TO1", "TO2"))
        a(f"| {m} | {f(tc.get(f'{m}_s42'))} | {f(tc.get(f'{m}_s43'))} | {per} |")
    a("")
    # ------------------------------------------------------------------ library size
    a("## 8. 没有、一条、十条目标任务示范（种子 42，原布局 + 移动 10cm）")
    a("")
    a("![库规模](figures/library.png)")
    a("")
    a("| 模型 | 库 | 原布局 /200 | 移动10cm /200 | 对同模型 L1 的差（原布局 / 移动10cm） |")
    a("|---|---|---|---|---|")
    for m in "GRK":
        for lib_ in ("L0", "L1", "L10", "support_only"):
            x0, x1 = R["library"].get(f"{m}_{lib_}_none"), R["library"].get(f"{m}_{lib_}_shift10")
            if not (x0 or x1):
                continue
            c0, c1 = R["library"].get(f"{m}_{lib_}_vs_L1_none"), R["library"].get(f"{m}_{lib_}_vs_L1_shift10")
            dd = "—" if lib_ == "L1" else f"{d(c0)}（p={p_(c0)}）/ {d(c1)}（p={p_(c1)}）"
            a(f"| {m} | {LIBN[lib_]} | {f(x0)} | {f(x1)} | {dd} |")
    a("")
    a("G 在 L10 与 L1 使用同一条（回合号最小的）示范，配置相同；L10 只对 R/K 改变候选。L10 的结果不能写成单示范 ICL 的提升。"
      "support_only 只用当前提供的那一条支持回合作候选，与训练时的候选分布不同，只作推理诊断。")
    a("")
    # ------------------------------------------------------------------ outcomes
    a("## 9. 布局扰动下的收益与失败位置")
    a("")
    a("![失败分解](figures/outcomes.png)")
    a("")
    a("| 模型 | 扰动 | 成功 | 抬起目标后未完成放置 | 没抬起目标 | 选错物体 | 从未合夹爪 |")
    a("|---|---|---|---|---|---|---|")
    for p in ("none", "shift5", "shift10", "swap"):
        for m in "BGRK":
            o_ = R["outcomes"].get(f"{m}_{p}")
            if not o_:
                continue
            g = lambda k: o_.get(k, {"n": 0})["n"]  # noqa: E731
            a(f"| {m} | {PL[p]} | {g('success')} | {g('place_failure')} | {g('grasp_failure')} | {g('wrong_object')} | {g('no_close')} |")
    a("")
    a("分类规则（只读 layout_eval 的仿真记录，按第一处失败）：目标物体被抬起 5cm 以上但任务未完成 → 放置失败；其他物体被抬起，"
      "或第一次合夹爪时离另一个物体 < 5cm（水平）且比离目标近 → 选错物体；有合夹爪但没抬起目标 → 抓取失败；从未合夹爪 → 单列。")
    a("")
    a("移动 5/10cm 时第一次合夹爪离目标旧位置更近的比例：" + "；".join(
        f"{k} {x['old']}/{x['old'] + x['new']}" for k, x in sorted(R["first_close"].items())) + "。")
    a("")
    # ------------------------------------------------------------------ refresh
    a("## 10. 每次查询都重新检索")
    a("")
    rx = R.get("refresh_example")
    if rx:
        a(f"固定样例：K、种子 42、L1、O1 原布局、初始状态 0（每格唯一保存视频的那一次）。{rx['queries']} 次查询全部重新检索（refreshed {rx['refreshed']}），"
          f"出现 {rx['distinct_id_sets']} 种不同的 top-3 组合，检索到的回合 {rx['episodes']}。")
        a("")
        a("![连续查询的阶段、检索段起始帧和相似度](figures/refresh.png)")
        a("")
    # ------------------------------------------------------------------ latency
    a("## 11. 延迟、显存与成本")
    a("")
    a("![每次查询耗时](figures/latency.png)")
    a("")
    a("| 模型 | 查询编码 | 排序 | 读条目 | 示范 KV | 动作采样 | 每次查询合计 |")
    a("|---|---|---|---|---|---|---|")
    for m in "BGRK":
        lat = R["latency"].get(m, {})
        g = lambda k: "—" if k not in lat else f"{lat[k]['median_of_trial_medians']:.1f}"  # noqa: E731
        a(f"| {m} | {g('encode_ms')} | {g('rank_ms')} | {g('build_ms')} | {g('kv_ms')} | {g('sample_ms')} | {g('total_ms')} |")
    a("")
    a("单位 ms，各回合中位数的中位数（不含每回合第一次查询）；评测时每卡 3 个评测进程，K 的 3 个进程共用该卡上的 1 个检索服务。")
    a("")
    gm = N.get("gpu_memory")
    if gm:
        a(f"评测期间每卡显存最高 {max(gm['gpu_used_max_mib'].values()):,.0f} MiB；单个进程显存中位数 {gm['process_mib_median']:,.0f} MiB。")
        a("")
    tt = N["training_times"]
    a("| 训练 | 开始 | 结束 | 小时 | s/步（1000–19999） |")
    a("|---|---|---|---|---|")
    for k, x in sorted(tt.items()):
        a(f"| {k} | {x['start']} | {x['end']} | {x.get('hours', '—')} | {x['s_per_step_1000_19999']} |")
    a("")
    a("![训练 loss](figures/loss.png)")
    a("")
    # ------------------------------------------------------------------ stage
    a("## 12. 阶段信息：训练与闭环怎样对应")
    a("")
    a(f"离线标签（训练和库用的）由 HDF5 原录制状态读出；同一状态机在实时仿真里读出的序列（按 OpenVLA 规则重做回放，与闭环读法完全相同）逐帧一致 "
      f"{100 * m1['stage_agreement_recorded_vs_replay']:.1f}%，离转换 > 3 帧处 {100 * m1['stage_agreement_away_from_transitions']:.1f}%，"
      f"转换 ±3 帧内的 {m1['uncertain_boundary_frames']:,} 个不确定边界帧 {100 * m1['stage_agreement_near_transitions']:.1f}%；"
      f"同一转换的帧号差中位数 {m1['transition_offset_replay_minus_recorded']['median']:.0f}，p10/p90 = "
      f"{m1['transition_offset_replay_minus_recorded']['p10']:.0f}/{m1['transition_offset_replay_minus_recorded']['p90']:.0f}。"
      f"与旧离线标签（带“保持到结束”的未来信息，只作交叉检查）相比，抓取确认中位数晚 "
      f"{m1['old_label_offsets']['grasp_confirm_minus_old_grasp_end']['median']:.0f} 帧（连续 3 步的定义所致），放置确认中位数晚 "
      f"{m1['old_label_offsets']['place_confirm_minus_old_settle']['median']:.0f} 帧。"
      f"{m1['reached_done']}/{N['counts']['library']['episodes'] + N['counts']['retrieval_probe']['episodes'] + N['counts']['val']['episodes'] + N['counts']['policy']['episodes'] + N['counts']['held_out']['episodes']} 条示范到达 DONE。")
    a("")
    cl = N["closed_loop_stage"]
    a("| 模型（主实验留出） | 回合 | 抓取确认的回合 | 确认帧中位数 | 出现回退的回合 | 失败回合的最终阶段 | 成功但阶段未到 DONE |")
    a("|---|---|---|---|---|---|---|")
    for m in "BGRK":
        x = cl.get(m)
        if x:
            a(f"| {m} | {x['trials']} | {x['grasp_confirmed']} | {x['grasp_frame_median']} | {x['trials_with_fallback']} | "
              f"{x['failure_final_stage']} | {x['success_but_not_done']} |")
    a("")
    a("闭环中环境在全部目标谓词首次成立的那一步就判成功并结束，而状态机要求谓词连续 3 步，所以成功回合通常停在 PLACE。"
      "阶段只在每 5 步的查询网格上被读取：一次转换最晚在 4 步后才进入提示和候选过滤。")
    a("")
    # ------------------------------------------------------------------ diag
    a("## 13. 过滤与无示范诊断（种子 42，同一个 K 检查点，只改推理）")
    a("")
    dg = R["diag"]
    a(f"- 关闭 stage 硬过滤（仍给相同 Subtask 文本）：原布局 {f(dg.get('K_nofilter_none'))}，对过滤版 {d(dg.get('K_nofilter_vs_K_none'))}pp（p={p_(dg.get('K_nofilter_vs_K_none'))}）；"
      f"移动 10cm {f(dg.get('K_nofilter_shift10'))}，{d(dg.get('K_nofilter_vs_K_shift10'))}pp（p={p_(dg.get('K_nofilter_vs_K_shift10'))}）。这测的是过滤敏感性，不是训练了一个不知道阶段的模型。")
    a(f"- K 不给示范（所有槽为空）：原布局 {f(dg.get('K_nodemo_none'))}；对 K 自己 {d(dg.get('K_nodemo_vs_K_none'))}pp，对 B {d(dg.get('K_nodemo_vs_B_none'))}pp。"
      "这一输入对 K 是分布外的，不能代替 B 的主比较。")
    a("")
    # ------------------------------------------------------------------ val
    a("## 14. 工程 val（8 个训练任务 × 初始状态 40–44）")
    a("")
    a("| 模型 | 种子42 /40 | 种子43 /40 |")
    a("|---|---|---|")
    for m in "BGRK":
        a(f"| {m} | {f(R['val'].get(f'{m}_s42'))} | {f(R['val'].get(f'{m}_s43'))} |")
    a("")
    a("val 只用于检查运行，没有据此改变算法、步数或任何设置。")
    a("")
    for sec in ("与此前工作的差别", "结论边界与未做项目"):
        if nt.get(sec):
            a(f"## {sec}")
            a("")
            a(nt[sec])
            a("")
    # ------------------------------------------------------------------ trace
    cc = N["cell_checks"]
    a("## 可追溯性")
    a("")
    a(f"- 计划内 {cc['planned_trials']:,} 次（最终 11,000 + val 320），找到 {cc['found_trials']:,} 次；缺 {len(cc['missing'])} 格；"
      f"代码版本 {cc['code_versions']}（冻结 `{cc['frozen_code']}`），layout_eval {cc['layout_eval']}。")
    a("- [numbers.json](numbers.json)（本报告的全部数字及来源）、[checks.json](checks.json)、生成脚本 `scripts/report/`、"
      "冻结计划 `outputs/frozen_plan.json`、执行记录 `PROGRESS.md`。")
    a("- 重生成：`source env.sh && python scripts/report/make_report.py`（只读结果文件，只写 `outputs/report/`）。")
    a("")
    return "\n".join(L)


def pct100(x):
    return "—" if x is None else f"{100 * x:.1f}%"
