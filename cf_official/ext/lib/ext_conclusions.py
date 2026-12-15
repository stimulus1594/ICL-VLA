"""Section 4 of REPORT_EXT.md: answers to the six questions of GOAL_EXT.md section 0, every number read from
numbers_ext.json (this task) or the main task's numbers.json (question 6)."""

from __future__ import annotations

import json

import ext_report as X


def pc(k, n) -> str:
    return f"{100 * k / n:.0f}%"


def fr(k, n) -> str:
    return f"{k}/{n}（{100 * k / n:.0f}%）"


def conclusions(N: dict, chk: dict) -> list[str]:
    L: list[str] = []
    w = L.append
    RT, O, S, P, C = N["rt"], N["other"], N["cf_side"], N["probe"], N["cells"]
    main = json.loads((X.CO / "outputs" / "report" / "numbers.json").read_text())
    w("## 4. 结论")
    w("")
    # Q1 ------------------------------------------------------------------------------------------------------------
    w("### 问题 1：把示范按物体的实际位移平移过去，官方模型会不会跟着走？挪动和交换后的成功率能恢复多少？和 CF\\* 比怎样？")
    w("")
    rn, r5, r10, rsw = RT["rt_none/held"], RT["rt_shift5/held"], RT["rt_shift10/held"], RT["rt_swap/held_object"]
    w(f"- 成功（留出 4 个任务，/200；交换 O1+O2，/100）：平移后的示范 不动 {rn['success']}、挪 5 cm {r5['success']}、挪 10 cm {r10['success']}、交换 {rsw['success']}；"
      f"不平移（主任务）{rn['official_success']}、{r5['official_success']}、{r10['official_success']}、{rsw['official_success']}。"
      f"按初始状态配对（只有平移成功 / 只有不平移成功）：不动 {rn['paired_rt_vs_official']['only_a']} / {rn['paired_rt_vs_official']['only_b']}（p = {X.fmt_p(rn['paired_rt_vs_official']['p'])}），"
      f"挪 5 cm {r5['paired_rt_vs_official']['only_a']} / {r5['paired_rt_vs_official']['only_b']}（p = {X.fmt_p(r5['paired_rt_vs_official']['p'])}），"
      f"挪 10 cm {r10['paired_rt_vs_official']['only_a']} / {r10['paired_rt_vs_official']['only_b']}（p = {X.fmt_p(r10['paired_rt_vs_official']['p'])}），"
      f"交换 {rsw['paired_rt_vs_official']['only_a']} / {rsw['paired_rt_vs_official']['only_b']}（p = {X.fmt_p(rsw['paired_rt_vs_official']['p'])}）。")
    f10, fo10 = r10["first_close"], r10["official_first_close"]
    fsw, fosw = rsw["first_close"], rsw["official_first_close"]
    w(f"- 跟着走：挪 10 cm 时第一次合上离老 / 新位置更近 {f10.get('old', 0)} / {f10.get('new', 0)}（不平移 {fo10.get('old', 0)} / {fo10.get('new', 0)}），"
      f"交换时 {fsw.get('old', 0)} / {fsw.get('new', 0)}（不平移 {fosw.get('old', 0)} / {fosw.get('new', 0)}）。")
    fr10 = r10.get("fate_vs_rt_none") or {}
    w(f"- 挪 10 cm 时，平移后的示范在不动时成功的 {fr10.get('base_success', 0)} 次里，保住 {fr(fr10.get('success', 0), fr10.get('base_success', 1))}，变成去老位置而失败 {fr(fr10.get('fail_old', 0), fr10.get('base_success', 1))}；"
      f"不平移时去老位置而失败 {fr(r10['official_fate_vs_official_none'].get('fail_old', 0), r10['official_fate_vs_official_none']['base_success'])}。")
    cf10 = r10.get("cf_a2_rt_fate") or {}
    w(f"- CF\\* 的同一实验（relayout `cf_a2_rt`）：不动 {rn['cf_a2_rt_success']}、挪 5 cm {r5['cf_a2_rt_success']}、挪 10 cm {r10['cf_a2_rt_success']}（/200）、交换 {rsw['cf_a2_rt_success']}/100，"
      f"不平移的 CF\\* {rn['cf_a2_success']}、{r5['cf_a2_success']}、{r10['cf_a2_success']}、{rsw['cf_a2_success']}；CF\\* + 平移挪 10 cm 时去老位置而失败 {fr(cf10.get('fail_old', 0), cf10.get('base_success', 1))}。")
    so1, so2 = RT["rt_swap/O1"], RT["rt_swap/O2"]
    c1 = C["ext/rt_swap/O1"]
    w(f"- 交换分任务：O2 平移后 {so2['success']}/50，第一次合上离新位置更近 {so2['first_close'].get('new', 0)}/50（CF\\* + 平移 {so2['cf_a2_rt_success']}/50）；"
      f"O1 平移后仍是 {so1['success']}/50，第一次合上离老位置更近 {so1['first_close'].get('old', 0)}/50，换过去的番茄酱罐被抬起 {c1.get('partner_lifted')} 次、牛奶被抬起 {c1.get('target_lifted')} 次（CF\\* + 平移也是 {so1['cf_a2_rt_success']}/50）。"
      f"O1 交换时牛奶挪了 {c1['d_target_cm'][1]} cm，是所有平移格子里最大的位移。")
    w(f"- 回答：会跟着走，但只恢复一部分。挪 10 cm 时成功从 {r10['official_success']} 到 {r10['success']}（p = {X.fmt_p(r10['paired_rt_vs_official']['p'])}，不显著），去老位置而失败的比例从 "
      f"{pc(r10['official_fate_vs_official_none'].get('fail_old', 0), r10['official_fate_vs_official_none']['base_success'])} 降到 {pc(fr10.get('fail_old', 0), fr10.get('base_success', 1))}，"
      f"但离新位置更近却失败的从 {pc(r10['official_fate_vs_official_none'].get('fail_new', 0), r10['official_fate_vs_official_none']['base_success'])} 升到 {pc(fr10.get('fail_new', 0), fr10.get('base_success', 1))}：路线对了，抓不住的多了。"
      f"交换的 O2 几乎完全恢复，O1 没有恢复。和 CF\\* 的同一实验几乎一样（挪 10 cm {r10['success']} 对 {r10['cf_a2_rt_success']}，交换 {rsw['success']} 对 {rsw['cf_a2_rt_success']}，两个模型都在 O2 恢复、在 O1 不恢复）。")
    w("")
    # Q2, Q3 -----------------------------------------------------------------------------------------------------------
    nb = O["no_prompt/held"]["none"]
    npr, nde = O["no_prompt/held"], O["no_demo/held"]
    w("### 问题 2：不给指令（示范照常），成功率还剩多少？示范本身能不能说明要做哪个任务？")
    w("")
    w(f"- 不给指令：{npr['success']}/200（给指令时 {nb}/200；配对 {npr['paired_none_vs_cond']['only_a']} / {npr['paired_none_vs_cond']['only_b']}，p = {X.fmt_p(npr['paired_none_vs_cond']['p'])}）。分任务："
      + "，".join(f"{k} {O[f'no_prompt/{k}']['success']}（给指令 {O[f'no_prompt/{k}']['none']}）" for k in X.HELD) + "。")
    w(f"- 以前的模型（S1、S2 原始渲染）：CF-R 不给指令 {S['CF-R/no_prompt']['total']}/200，CF-P {S['CF-P/no_prompt']['total']}/200。")
    oth = sum(O[f"no_prompt/{k}"]["other_success"] or 0 for k in X.HELD)
    w(f"- 回答：还剩 {pc(npr['success'], nb)}（{npr['success']}/{nb}）。不给指令时四个任务都还有成功，完成配对任务的一次也没有（{oth}/200；每个场景里都有配对任务的物体），"
      f"所以示范本身就能说明要做哪个任务；指令把成功再提高 {nb - npr['success']} 次（主要在 S1、S2、O1）。")
    w("")
    w("### 问题 3：去掉示范（只给指令），成功率还剩多少？")
    w("")
    w(f"- 去掉示范：{nde['success']}/200（配对 {nde['paired_none_vs_cond']['only_a']} / {nde['paired_none_vs_cond']['only_b']}，p = {X.fmt_p(nde['paired_none_vs_cond']['p'])}）。分任务："
      + "，".join(f"{k} {O[f'no_demo/{k}']['success']}" for k in X.HELD) + "。")
    w(f"- 以前的模型：CF-R 无示范 {S['CF-R/no_demo']['total']}/200，CF-P {S['CF-P/no_demo']['total']}/200，CF\\*+DS {S['CF*+DS/no_demo']['total']}/200。")
    left = "一次也不成功" if nde["success"] == 0 else "剩 %d 次" % nde["success"]
    w(f"- 回答：{left}。只给指令时官方模型做不了留出任务，成功全部要靠示范。")
    w("")
    # Q4 ---------------------------------------------------------------------------------------------------------------
    e2, e3 = O["demo_ep2/held"], O["demo_ep3/held"]
    w("### 问题 4：用同一任务的第 2、第 3 条示范，成功率波动多大？")
    w("")
    w(f"- 第 1 条（A8 示范，主任务）{nb}/200，第 2 条 {e2['success']}/200（配对 p = {X.fmt_p(e2['paired_none_vs_cond']['p'])}），第 3 条 {e3['success']}/200（p = {X.fmt_p(e3['paired_none_vs_cond']['p'])}）。分任务（第 1 / 2 / 3 条）："
      + "，".join(f"{k} {O[f'demo_ep2/{k}']['none']} / {O[f'demo_ep2/{k}']['success']} / {O[f'demo_ep3/{k}']['success']}" for k in X.HELD) + "。")
    big = [k for k in X.HELD if O[f"demo_ep2/{k}"]["paired_none_vs_cond"]["p"] < 0.05 or O[f"demo_ep3/{k}"]["paired_none_vs_cond"]["p"] < 0.05]
    w(f"- 回答：合计只差 {nb - min(e2['success'], e3['success'])} 次以内，三条示范在合计上分不出；"
      + (f"单个任务里显著不同的是 {'、'.join(big)}（" + "，".join(f"{k} 第 2 条 p = {X.fmt_p(O[f'demo_ep2/{k}']['paired_none_vs_cond']['p'])}、第 3 条 p = {X.fmt_p(O[f'demo_ep3/{k}']['paired_none_vs_cond']['p'])}" for k in big) + "）。" if big else "单个任务也都不显著。"))
    w("")
    # Q5 ---------------------------------------------------------------------------------------------------------------
    w("### 问题 5：离线探针：把示范的图像、状态、动作分别换掉，或者去掉示范、去掉指令，官方模型预测的动作变多少？和 CF\\* 比怎样？")
    w("")
    po, pcf, pds = P["official"], P["cf_a2"], P["cf_a2_demo_siglip"]
    ks = ("S1", "S2", "O1", "O2")
    rng = lambda d, v: (min(d[k][v]["change"] for k in ks), max(d[k][v]["change"] for k in ks))  # noqa: E731
    cfn = {"images": "img_mm", "states": "state_mm", "actions": "act_mm", "states_actions": "state_act_mm", "all": "all_mm", "no_demo": "no_demo"}
    parts = []
    for v, desc in (("images", "换图像"), ("states", "换状态"), ("actions", "换动作"), ("states_actions", "状态和动作都换"), ("all", "全换"), ("no_demo", "去掉示范")):
        a, b = rng(po, v), rng(pcf, cfn[v])
        parts.append(f"{desc} 官方 {a[0]:.4f}–{a[1]:.4f}，CF\\* {b[0]:.4f}–{b[1]:.4f}")
    a = rng(po, "no_prompt")
    w("- 前 5 步动作的平均绝对变化（四个任务的范围）：" + "；".join(parts) + f"；去掉指令 官方 {a[0]:.4f}–{a[1]:.4f}（demo_swap 没有测 CF\\* 的这一项）。")
    so = [po[k]["states"]["change"] / po[k]["actions"]["change"] for k in ks]
    sc = {k: pcf[k]["act_mm"]["change"] / pcf[k]["state_mm"]["change"] for k in ks}
    nd = [po[k]["no_demo"]["change"] / pcf[k]["no_demo"]["change"] for k in ks]
    w(f"- 官方模型：换状态的变化是换动作的 {min(so):.0f}–{max(so):.0f} 倍，换动作和换图像一样几乎不改变预测；状态和动作都换、全换和只换状态差不多。"
      f"CF\\*：换动作的变化是换状态的 " + "、".join(f"{k} {sc[k]:.1f}" for k in ks) + " 倍（Spatial 主要读动作，Object 两者相当）。"
      f"去掉示范时官方的变化是 CF\\* 的 {min(nd):.1f}–{max(nd):.1f} 倍：它的预测比 CF\\* 更依赖示范。")
    mae = {k: (po[k]["task"]["mae"], po[k]["no_demo"]["mae"], pcf[k]["all_task"]["mae"]) for k in ks}
    w("- 预测对真值的平均绝对误差（本任务示范 / 去掉示范；CF\\* 本任务示范）：" + "，".join(f"{k} {v[0]:.4f} / {v[1]:.4f}；{v[2]:.4f}" for k, v in mae.items()) + "。")
    w("")
    # Q6 ---------------------------------------------------------------------------------------------------------------
    w("### 问题 6：结合主任务，官方模型是怎样使用示范的？")
    w("")
    mp = main["parts"]
    w(f"- 官方模型主要用示范的状态序列（末端走过的路线）：闭环里换掉示范的状态，成功从 {mp['task/held']['official']}/200 掉到 {mp['states/held']['official']}/200，换掉动作不变（{mp['actions/held']['official']}/200），换掉图像不变（{mp['images/held']['official']}/200）（主任务第 5 节）；离线探针一致（问题 5）。")
    w(f"- 它照着这条路线去示范里物体所在的地方：交换以后 {main['agg']['official/swap/held_object']['success']}/100，挪 10 cm 时不动时成功的试验 {fr(main['agg']['official/shift10/held']['none_success_fate'].get('fail_old', 0), main['agg']['official/shift10/held']['none_success'])} 变成去老位置而失败（主任务第 3 节）。"
      f"把路线按物体的位移平移过去以后，挪 10 cm 恢复到 {r10['success']}/200（不平移 {r10['official_success']}），交换恢复到 {rsw['success']}/100（不平移 {rsw['official_success']}）（问题 1）。")
    w(f"- 指令和示范：去掉示范只剩 {nde['success']}/200，不给指令还有 {npr['success']}/200；换成同一任务的另一条示范 {e2['success']}、{e3['success']}/200。"
      "官方模型在留出任务上离不开示范，示范决定做哪个任务，指令只起辅助作用。")
    w(f"- 结论：官方模型把示范当成一条要走的路线来用：它读示范的状态序列（离线探针里换状态的变化是换动作的 {min(so):.0f} 倍以上，换图像也几乎没影响），照着它把末端送到示范里物体所在的位置。"
      "物体不在那里时它多半还是去那里（主任务），把路线挪到物体现在的位置它就跟过去（本任务问题 1）。这和 CF\\* 一样是在重放示范轨迹，只是 CF\\* 读的是示范的动作序列。")
    w("")
    return L
