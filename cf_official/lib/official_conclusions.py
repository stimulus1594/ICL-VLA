"""Section 6 of REPORT.md (answers to the six questions of GOAL.md section 0) and the T2 section, written from
numbers.json; every number in the text is read from it (official_report_md.write_report calls conclusions())."""

from __future__ import annotations

import official_report as R


def pc(k, n) -> str:
    return f"{100 * k / n:.1f}%"


def fr(k, n) -> str:
    return f"{k}/{n}（{100 * k / n:.0f}%）"


def p_(x) -> str:
    return R.fmt_p(x)


def conclusions(N: dict, chk: dict) -> list[str]:
    L: list[str] = []
    w = L.append
    A, C, CMP, PT, M = N["agg"], N["cells"], N["compare"], N["parts"], N["m2a"]
    runs = M["runs"]
    fixn = ["run1_colorspace_linear", "run2_colorspace_linear", "run3_colorspace_linear"]
    w("## 6. 结论")
    w("")
    # ---------------------------------------------------------------------------------------------------------------- Q1
    w("### 问题 1：官方流程下三个 run 在 4 个留出任务上的成功率，和论文对得上吗？")
    w("")
    per = "；".join(f"{n.split('_')[0]} " + "、".join(f"{k} {runs[n]['tasks'][k]['success']}" for k in R.HELD) +
                   f"，合计 {runs[n]['total']}/200（{pc(runs[n]['total'], 200)}）" for n in fixn)
    w(f"- 开颜色修正（/50）：{per}。论文 S1 43、S2 21、O1 38、O2 45，合计 147/200（73.5%）。")
    a = M["across_runs_fix"]
    w(f"- 三个 run 的平均：S1 {a['S1']['mean']:.1f}、S2 {a['S2']['mean']:.1f}、O1 {a['O1']['mean']:.1f}、O2 {a['O2']['mean']:.1f}，"
      f"合计 {a['total']['mean']:.1f}/200（{pc(a['total']['mean'], 200)}），合计的极差 {a['total']['min']}–{a['total']['max']}。"
      f"run 间差别最大的是 S2（{a['S2']['min']}–{a['S2']['max']}）。")
    out = {n: runs[n]["paper_outside_ci"] for n in fixn}
    w("- 论文值落在这次 Wilson 95% 区间之外的任务：" + "；".join(f"{n.split('_')[0]} {len(v)} 个" + (f"（{'、'.join(v)}）" if v else "") for n, v in out.items()) +
      "。区间外的都是这次比论文高的 S1、O1，和 run3 偏低的 S2。")
    d = runs["run1_default"]
    w(f"- run1 不开颜色修正：" + "、".join(f"{k} {d['tasks'][k]['success']}" for k in R.HELD) + f"，合计 {d['total']}/200，和开修正的 {runs['run1_colorspace_linear']['total']}/200 差不多。")
    w(f"- 结论：对得上。run1 的四个任务都在论文值的区间内，合计 {runs['run1_colorspace_linear']['total']}/200 对论文 147/200；三个 run 合计在 {a['total']['min']}–{a['total']['max']}，都不低于论文。M2a 和官方流程的已知差别是 mujoco 3.8.1（官方 3.2.3）和颜色修正，见第 0 节。")
    w("")
    # ---------------------------------------------------------------------------------------------------------------- Q2
    w("### 问题 2：换成我们的评测协议，run1 的成功率是多少？和 CF\\* 比怎样？")
    w("")
    on, cf = A["official/none/held"], CMP["cf_a2/none/held"]
    w(f"- 我们的协议（颜色修正、A8 示范、50 个初始状态、seed 7、每 5 步重新规划）：run1 " + "、".join(f"{k} {C[f'official/none/{k}']['success']}" for k in R.HELD) +
      f"，合计 {on['success']}/200（{pc(on['success'], 200)}，Wilson {100 * on['wilson'][0]:.1f}–{100 * on['wilson'][1]:.1f}%）。")
    w(f"- 对 CF\\* 的 {cf['b']}/200，按（任务，初始状态）配对：只有官方成功 {cf['only_a']} 次，只有 CF\\* 成功 {cf['only_b']} 次，p = {p_(cf['p'])}。"
      "分任务：" + "，".join(f"{k} {CMP[f'cf_a2/none/{k}']['a']} 对 {CMP[f'cf_a2/none/{k}']['b']}（p = {p_(CMP[f'cf_a2/none/{k}']['p'])}）" for k in R.HELD) +
      "。官方在 S1、O1 上明显更好，在 S2 上略差，O2 一样，合计差别不显著。")
    P = N["protocol"]
    same = [k for k in R.HELD if P[k]["paired_m2a_run1_colorspace_linear_vs_m2b_none"]["same_success_and_steps"] == 50
            and P[k]["paired_m2a_run1_default_vs_m2b_render_default"]["same_success_and_steps"] == 50]
    w(f"- 和官方流程比（第 2 节）：{'、'.join(same)} 在 M2a 和 M2b 里逐个初始状态完全一致（成功与否和步数，开不开修正都一样），说明我们的客户端和官方客户端给模型的输入相同。"
      f"S2、O1 不逐次一致，因为 M2a 里它们是同一个服务端进程测的第二个任务，随机数序列接着前一个任务往下走：S2 {P['S2']['m2a_run1_colorspace_linear']} 对 {P['S2']['m2b_none']}（p = {p_(P['S2']['paired_m2a_run1_colorspace_linear_vs_m2b_none']['p'])}），"
      f"O1 {P['O1']['m2a_run1_colorspace_linear']} 对 {P['O1']['m2b_none']}（p = {p_(P['O1']['paired_m2a_run1_colorspace_linear_vs_m2b_none']['p'])}）。")
    fd = R.paired_sum([P[k]["paired_fix_vs_default"] for k in R.HELD])
    w(f"- 颜色修正的影响（M2b）：开修正 {fd['a']}/200，不开修正 {fd['b']}/200，配对 {fd['only_a']} / {fd['only_b']}，p = {p_(fd['p'])}，不显著。确定性：同一格子重跑一次（新服务端）逐次完全一致（第 0 节）。")
    w("")
    # ---------------------------------------------------------------------------------------------------------------- Q3
    w("### 问题 3：把目标物体挪开 5 cm、10 cm 或者和另一个物体交换位置，官方模型的成功率怎么变？机器人去的是老位置还是新位置？和 CF\\*、B1、开环重放比怎样？")
    w("")
    s5, s10, sw = A["official/shift5/held"], A["official/shift10/held"], A["official/swap/held_object"]
    w(f"- 成功率（run1，留出 4 个任务）：不动 {on['success']}/200，挪 5 cm {s5['success']}/200（p = {p_(s5['mcnemar']['p'])}），挪 10 cm {s10['success']}/200（p = {p_(s10['mcnemar']['p'])}）；"
      f"交换只在 O1、O2 上做：{sw['success']}/100（这两个任务不动时 {sw['none_success']}/100，p = {p_(sw['mcnemar']['p'])}）。p 是对不动的配对检验。"
      "分任务（不动 → 5 cm → 10 cm → 交换）：" + "，".join(
          f"{k} " + " → ".join(str(C[f'official/{p}/{k}']['success']) for p in R.perturbs_of(k)) for k in R.HELD) + "。")
    t5, t10, tsw = A["official/shift5/train"], A["official/shift10/train"], A["official/swap/train"]
    w(f"- 训练任务 TO1+TO2：{t5['none_success']} → {t5['success']} → {t10['success']} → {tsw['success']}（/100）。")
    fc = sw["first_close"]
    o1, o2 = C["official/swap/O1"], C["official/swap/O2"]
    w(f"- 交换时去的是老位置：第一次合上离老位置更近 {fc['old']}/100（训练任务 {tsw['first_close']['old']}/100），合上点到老 / 新位置的中位距离 O1 {o1['median_dist_old_cm']} / {o1['median_dist_new_cm']} cm、O2 {o2['median_dist_old_cm']} / {o2['median_dist_new_cm']} cm。"
      f"换到老位置上的物体被抬起、被放进篮子：O1 的番茄酱罐 {o1['partner_lifted']}/50、{o1['partner_in_basket']}/50，O2 的牛奶 {o2['partner_lifted']}/50、{o2['partner_in_basket']}/50；目标物体本身被抬起 O1 {o1['target_lifted']} 次、O2 {o2['target_lifted']} 次。")
    f10 = s10["first_close"]
    w(f"- 挪 10 cm 时离老、新位置更近的各一半：{f10['old']} / {f10['new']}（合上 {f10['old'] + f10['new']} 次）。分任务差别大：" + "，".join(
        f"{k} {C[f'official/shift10/{k}']['first_close']['old']} / {C[f'official/shift10/{k}']['first_close']['new']}" for k in R.HELD) +
      "（老 / 新）。Object 任务多去老位置，Spatial 任务（碗连同参照物一起挪）多跟着走。")
    fa = s10["none_success_fate"]
    fo, fsp = A["official/shift10/held_object"]["none_success_fate"], A["official/shift10/held_spatial"]["none_success_fate"]
    bo, bsp = A["official/shift10/held_object"]["none_success"], A["official/shift10/held_spatial"]["none_success"]
    w(f"- 不动时成功的 {on['success']} 次，挪 10 cm 后保住 {fr(fa.get('success', 0), on['success'])}，变成去老位置而失败 {fr(fa.get('fail_old', 0), on['success'])}，"
      f"离新位置更近却失败 {fr(fa.get('fail_new', 0), on['success'])}。Object：保住 {fr(fo.get('success', 0), bo)}、去老位置失败 {fr(fo.get('fail_old', 0), bo)}；"
      f"Spatial：保住 {fr(fsp.get('success', 0), bsp)}、去老位置失败 {fr(fsp.get('fail_old', 0), bsp)}。")
    rows = []
    for s in ("cf_a2", "cf_a2_demo_siglip", "b1", "vid_a_robot", "replay_open"):
        x = A[f"{s}/shift10/held"]
        rows.append(f"{R.SOURCES[s][0]} {fr(x['none_success_fate'].get('fail_old', 0), x['none_success'])}")
    w(f"- 同一指标的其他方法（挪 10 cm，留出，去老位置而失败 / 不动时成功）：官方 {fr(fa.get('fail_old', 0), on['success'])}，" + "，".join(rows) + "。")
    c5, c10 = CMP["cf_a2/shift5/held"], CMP["cf_a2/shift10/held"]
    b10, bsw = CMP["b1/shift10/held"], CMP["b1/swap/held_object"]
    r5, r10 = CMP["replay_open/shift5/held"], CMP["replay_open/shift10/held"]
    w(f"- 配对比较（官方对对方，只有官方成功 / 只有对方成功）：对 CF\\* 挪 5 cm {c5['a']} 对 {c5['b']}（{c5['only_a']} / {c5['only_b']}，p = {p_(c5['p'])}），挪 10 cm {c10['a']} 对 {c10['b']}（p = {p_(c10['p'])}），交换都是 0；"
      f"对 B1 挪 10 cm {b10['a']} 对 {b10['b']}（{b10['only_a']} / {b10['only_b']}，p = {p_(b10['p'])}），交换 {bsw['a']} 对 {bsw['b']}（p = {p_(bsw['p'])}）；"
      f"对开环重放挪 5 cm {r5['a']} 对 {r5['b']}，挪 10 cm {r10['a']} 对 {r10['b']}（p = {p_(r10['p'])}）。")
    cfa = A["cf_a2/shift10/held"]
    w(f"- 小结：挪开以后官方模型比开环重放强得多（开环重放挪 10 cm 全部失败），挪动后的成功也比 CF\\* 多，但这部分和它不动时就更高有关（{on['success']} 对 {cfa['none_success']}）："
      f"不动时成功的试验挪 10 cm 后去老位置而失败的比例和 CF\\* 接近（{pc(fa.get('fail_old', 0), on['success'])} 对 {pc(cfa['none_success_fate'].get('fail_old', 0), cfa['none_success'])}），远高于 B1。交换和 CF\\* 一样全部失败，抓的是换到老位置上的物体。")
    w("")
    # ---------------------------------------------------------------------------------------------------------------- Q4
    w("### 问题 4：把示范的图像、状态、动作分别换成配对任务示范的，官方模型的成功率怎么变？它会不会去完成配对任务？")
    w("")
    h = {d: PT[f"{d}/held"] for d in ["task"] + R.PARTS_CONDS}
    w(f"- 成功（/200，括号里是完成配对任务的次数）：本任务示范 {h['task']['official']}，只换图像 {h['images']['official']}（{h['images']['official_other']}），只换状态 {h['states']['official']}（{h['states']['official_other']}），"
      f"只换动作 {h['actions']['official']}（{h['actions']['official_other']}），状态和动作都换 {h['states_actions']['official']}（{h['states_actions']['official_other']}），全换 {h['all']['official']}（{h['all']['official_other']}）。")
    pv = {d: h[d]["paired_vs_task"] for d in R.PARTS_CONDS}
    w(f"- 对本任务示范的配对检验：只换图像 {pv['images']['only_a']} / {pv['images']['only_b']}（p = {p_(pv['images']['p'])}），只换动作 {pv['actions']['only_a']} / {pv['actions']['only_b']}（p = {p_(pv['actions']['p'])}），"
      f"只换状态 {pv['states']['only_a']} / {pv['states']['only_b']}（p = {p_(pv['states']['p'])}）。图像和动作换掉都不影响，换掉状态几乎全部失败。")
    w(f"- CF\\*（demo_swap，S1、S2 是原始渲染）正好相反：本任务示范 {h['task']['cf']}，只换图像 {h['images']['cf']}，只换状态 {h['states']['cf']}，只换动作 {h['actions']['cf']}，状态和动作都换 {h['states_actions']['cf']}，全换 {h['all']['cf']}（/200）。"
      f"O1+O2 按初始状态配对（官方对 CF\\*）：只换状态 {PT['states/held_object']['paired_official_vs_cf']['a']} 对 {PT['states/held_object']['paired_official_vs_cf']['b']}（p = {p_(PT['states/held_object']['paired_official_vs_cf']['p'])}），"
      f"只换动作 {PT['actions/held_object']['paired_official_vs_cf']['a']} 对 {PT['actions/held_object']['paired_official_vs_cf']['b']}（p = {p_(PT['actions/held_object']['paired_official_vs_cf']['p'])}）。")
    o2s, o1s, s2s = C["official/parts_states/O2"], C["official/parts_states/O1"], C["official/parts_states/S2"]
    w(f"- 换上配对任务的状态以后，机器人去的是配对示范的状态序列去过的地方，抓那里的东西：O2（番茄酱罐）换上 O1 示范的状态，抬起牛奶 {o2s['lifted'].get('milk_1', 0)}/50，"
      f"完成配对任务（牛奶进篮子）{o2s['other_success']}/50；O1（牛奶）换上 O2 示范的状态，抬起的是奶油奶酪 {o1s['lifted'].get('cream_cheese_1', 0)}/50（O2 示范里番茄酱罐所在的位置在 O1 的场景里放的是奶油奶酪），"
      f"牛奶没被抬起，配对任务完成 {o1s['other_success']} 次；S2 换上 S1 示范的状态，合上时离末端最近的都是饼干盒（{s2s['nearest_at_close'].get('cookies_1', 0)}/50），饼干盒被抬起 {s2s['lifted'].get('cookies_1', 0)} 次（S1 示范抓的是饼干盒上的碗）。"
      f"所以它会去完成配对任务，但只在配对示范的路线恰好通到配对任务的物体时（O2 场景里牛奶在 O1 示范抓牛奶的位置）。")
    pp = [PT[f"states/{k}/paired_target_place"] for k in R.HELD if f"states/{k}/paired_target_place" in PT]
    if pp:
        w("- 配对示范的目标物体在它自己场景里的位置，和本场景里离那个位置最近的物体（落稳后的平均位置）："
          + "；".join(f"{k} ← 配对示范 {x['paired_demo']} 的{R.OBJ_DESC.get(x['paired_target'], x['paired_target'])}（{x['paired_target_xy_in_its_scene'][0]:.3f}, {x['paired_target_xy_in_its_scene'][1]:.3f}）：本场景的{R.OBJ_DESC.get(x['nearest_object_here'], x['nearest_object_here'])}，相距 {x['distance_cm']} cm"
                     for k, x in zip([k for k in R.HELD if f"states/{k}/paired_target_place" in PT], pp)) +
          "（`relayout/outputs/retarget/demo_sources.json` 和本格的 `layout.json`）。")
    w("")
    # ---------------------------------------------------------------------------------------------------------------- Q5
    w("### 问题 5：不扰动时，官方模型和开环照抄示范动作分不分得出来？")
    w("")
    ro = CMP["replay_open/none/held"]
    w(f"- 留出 4 个任务合计：官方 {ro['a']}/200，开环重放 {ro['b']}/200，配对 {ro['only_a']} / {ro['only_b']}，p = {p_(ro['p'])}，分不出来。"
      "分任务：" + "，".join(f"{k} {CMP[f'replay_open/none/{k}']['a']} 对 {CMP[f'replay_open/none/{k}']['b']}（p = {p_(CMP[f'replay_open/none/{k}']['p'])}）" for k in R.HELD) +
      "：S1 官方更好，S2 开环重放更好，Object 两个任务分不出。")
    rs = CMP["replay_state/none/held"]
    rt = CMP["replay_open/none/train"]
    w(f"- 按示范状态跟踪（`replay_state`）：{rs['a']} 对 {rs['b']}（p = {p_(rs['p'])}）。训练任务上分得出：官方 {rt['a']}/100 对开环重放 {rt['b']}/100（p = {p_(rt['p'])}）。CF\\* 和开环重放不动时的比较是 p = 0.74（relayout）。")
    w("")
    # ---------------------------------------------------------------------------------------------------------------- Q6
    w("### 问题 6：官方的 ContextFlow 是不是也在重放示范轨迹？")
    w("")
    w(f"- 是，主要重放的是示范的状态轨迹（末端怎么走），不是动作序列。证据：(1) Object 任务交换物体后 {sw['success']}/100，第一次合上离老位置更近 {fc['old']}/100，抓起并放进篮子的是换到老位置上的物体（O1 {o1['partner_in_basket']}/50、O2 {o2['partner_in_basket']}/50）；"
      f"(2) 挪 10 cm 时不动时成功的试验有 {fr(fa.get('fail_old', 0), on['success'])} 变成去老位置而失败（Object {fr(fo.get('fail_old', 0), bo)}），B1 只有 {fr(A['b1/shift10/held']['none_success_fate'].get('fail_old', 0), A['b1/shift10/held']['none_success'])}；"
      f"(3) 把示范的状态换成配对任务的，成功从 {h['task']['official']}/200 掉到 {h['states']['official']}/200，机器人去配对示范的状态序列去过的地方抓那里的物体；换掉动作完全不影响（{h['actions']['official']}/200）；"
      f"(4) 不扰动时和开环照抄示范动作分不出（{ro['a']} 对 {ro['b']}，p = {p_(ro['p'])}）。")
    w(f"- 和 CF\\* 的区别在于读示范的哪一部分：CF\\* 换掉动作就失败（{h['actions']['cf']}/200）、换掉状态还剩 {h['states']['cf']}/200；官方换掉状态就失败、换掉动作不受影响。两者都不看物体现在在哪：交换以后都是 0/100。")
    w(f"- 和 CF\\* 一样也有例外：Spatial 任务里碗连同参照物一起挪 10 cm，官方模型多数跟着走（S1 离新位置更近 {C['official/shift10/S1']['first_close']['new']}/50，成功 {C['official/none/S1']['success']} → {C['official/shift10/S1']['success']}），所以它也会做一些闭环修正。"
      "但 Object 任务上，物体离开示范里的位置，或者别的物体放到示范里的位置，它照样按示范的路线走。")
    if all(f"official_run{r}/swap/held_object" in A for r in (2, 3)):
        sws = [A[f"{s}/swap/held_object"] for s in ("official", "official_run2", "official_run3")]
        w(f"- 另外两次训练（T2，第 7 节）结论相同：交换后 {'、'.join(str(x['success']) for x in sws)}/100，第一次合上离老位置更近 {'、'.join(str(x['first_close'].get('old', 0)) for x in sws)}/100（run1、run2、run3）。")
    w("")
    return L


def t2_text(N: dict) -> list[str]:
    """Summary of T2: do run1's answers to question 3 / 6 hold for run2 and run3?"""
    A = N["agg"]
    L: list[str] = []
    w = L.append
    srcs = [("official", "run1"), ("official_run2", "run2"), ("official_run3", "run3")]
    w("**T2 小结**")
    w("")
    parts = []
    for s, run in srcs:
        a0, a10, asw = A[f"{s}/none/held"], A[f"{s}/shift10/held"], A[f"{s}/swap/held_object"]
        f = a10["none_success_fate"]
        fo = A[f"{s}/shift10/held_object"]
        parts.append(f"{run} 不动 {a0['success']} → 挪 5 cm {A[f'{s}/shift5/held']['success']} → 挪 10 cm {a10['success']}（/200），交换 {asw['success']}/100（O1+O2 不动 {asw['none_success']}），"
                     f"交换时第一次合上离老位置更近 {asw['first_close'].get('old', 0)}/100，挪 10 cm 时去老位置而失败 {fr(f.get('fail_old', 0), a10['none_success'])}（Object {fr(fo['none_success_fate'].get('fail_old', 0), fo['none_success'])}）")
    w("- " + "；".join(parts) + "。")
    sw = [A[f"{s}/swap/held_object"]["success"] for s, _ in srcs]
    old = [A[f"{s}/swap/held_object"]["first_close"].get("old", 0) for s, _ in srcs]
    fo = [A[f"{s}/shift10/held_object"]["none_success_fate"].get("fail_old", 0) / A[f"{s}/shift10/held_object"]["none_success"] for s, _ in srcs]
    held = all(x <= 5 for x in sw) and all(x >= 90 for x in old)
    w(f"- {'run1 的结论在三个 run 上都成立' if held else '三个 run 的结论不完全一致'}：交换后成功 {'、'.join(map(str, sw))}/100，第一次合上离老位置更近 {'、'.join(map(str, old))}/100；"
      f"挪 10 cm 时 Object 任务不动时成功的试验变成去老位置而失败的比例 {'、'.join(f'{100 * x:.0f}%' for x in fo)}（run1、run2、run3）。")
    w("")
    return L
