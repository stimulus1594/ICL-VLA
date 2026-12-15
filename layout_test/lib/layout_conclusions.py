"""Section 7 of REPORT.md: answers to the five questions of GOAL.md section 0. Every number is read from numbers.json
and is one that the tables of sections 1-6 print (counts, their percentages as printed there, p values); the
qualitative words are checked with asserts, so a change in the results stops the report instead of producing a wrong
sentence."""

from __future__ import annotations

import layout_report as R

CF = ["cf_a2", "cf_a2_demo_siglip"]


def agg(N, m, p, name):
    return N["agg"][f"{m}/{p}/{name}"]


def cell(N, m, p, k):
    return N["cells"][f"{m}/{p}/{k}"]


def tot(a, extra: str = "") -> str:
    return f"{a['success']}/{a['n']}（{100 * a['success'] / a['n']:.1f}%{'，' + extra if extra else ''}）"


def p_of(a) -> str:
    return R.fmt_p(a["mcnemar"]["p"])


def fc(a, side: str) -> int:
    return a["first_close"].get(side, 0)


def closed(a) -> int:
    return fc(a, "old") + fc(a, "new")


def fate(a, k: str) -> int:
    return a["none_success_fate"].get(k, 0)


def kept(a) -> str:  # as printed in the fate table
    return f"{fate(a, 'success')}/{a['none_success']}（{R.pct(fate(a, 'success'), a['none_success'])}）"


def fail_old(a) -> str:
    return f"{fate(a, 'fail_old')}/{a['none_success']}（{R.pct(fate(a, 'fail_old'), a['none_success'])}）"


def chain(N, m, k) -> str:
    return " → ".join(str(cell(N, m, p, k)["success"]) for p in R.perturbs_of(k))


def q1(N) -> list[str]:
    out = ["### 问题 1：目标物体挪开 5 cm、10 cm 或者和另一个物体交换位置以后，CF-A' 和 cf_a2_demo_siglip 在 4 个留出任务上的成功率", ""]
    for m in CF:
        n0, s5, s10 = (agg(N, m, p, "held") for p in ("none", "shift5", "shift10"))
        n0o, sw = agg(N, m, "none", "held_object"), agg(N, m, "swap", "held")
        assert s10["success"] < s5["success"] < n0["success"] and sw["success"] == 0 < n0o["success"]
        out.append(f"- {R.LABEL[m]}：不动 {tot(n0)}，挪 5 cm {tot(s5, 'p = ' + p_of(s5))}，挪 10 cm {tot(s10, 'p = ' + p_of(s10))}"
                   f"（p 是对不动的配对检验）；交换只在 O1、O2 上做，{tot(sw, 'p = ' + p_of(sw))}，这两个任务不动时 {tot(n0o)}。"
                   "分任务（不动 → 5 cm → 10 cm → 交换）：" + "，".join(f"{k} {chain(N, m, k)}" for k in R.HELD) + "。")
    s1 = {m: (cell(N, m, "none", "S1")["success"], cell(N, m, "shift10", "S1")["success"]) for m in CF}
    assert all(b >= a for a, b in s1.values())
    assert all(cell(N, m, "shift10", k)["success"] < cell(N, m, "none", k)["success"] for m in CF for k in ("S2", "O1", "O2"))
    out.append(f"- 两个模型都是挪得越远掉得越多，交换以后全部失败。只有 S1 不掉：碗连同下面的饼干盒挪 10 cm 后，CF-A' "
               f"{s1['cf_a2'][0]} → {s1['cf_a2'][1]}，cf_a2_demo_siglip {s1['cf_a2_demo_siglip'][0]} → {s1['cf_a2_demo_siglip'][1]}。")
    return out + [""]


def q2(N) -> list[str]:
    out = ["### 问题 2：机器人去的是示范里的老位置，还是物体现在的新位置？交换位置时，它是不是抓起了换到老位置上的那个物体？", ""]
    sw = {m: agg(N, m, "swap", "held") for m in CF}
    assert all(fc(a, "old") >= 0.9 * closed(a) for a in sw.values())
    c = {(m, k): cell(N, m, "swap", k) for m in CF for k in ("O1", "O2")}
    assert all(c[(m, "O1")]["target_lifted"] == 0 for m in CF)
    out.append(
        f"- 交换时去的是老位置，抓起的是换到那里的物体。第一次合上离老位置更近：CF-A' {fc(sw['cf_a2'], 'old')}/{closed(sw['cf_a2'])}，"
        f"cf_a2_demo_siglip {fc(sw['cf_a2_demo_siglip'], 'old')}/{closed(sw['cf_a2_demo_siglip'])}；合上点到老 / 新位置的中位距离 "
        + "，".join(f"{R.SHORT[m]} {k} {c[(m, k)]['median_dist_old_cm']} / {c[(m, k)]['median_dist_new_cm']} cm" for m in CF
                   for k in ("O1", "O2")) + "。"
        f"O1 里换过去的番茄酱罐被抬起 {c[('cf_a2', 'O1')]['partner_lifted']}/50 和 {c[('cf_a2_demo_siglip', 'O1')]['partner_lifted']}/50，"
        f"被放进篮子 {c[('cf_a2', 'O1')]['partner_in_basket']}/50 和 {c[('cf_a2_demo_siglip', 'O1')]['partner_in_basket']}/50"
        f"（CF-A'、cf_a2_demo_siglip，下同）；O2 里换过去的牛奶被抬起 {c[('cf_a2', 'O2')]['partner_lifted']}/50 和 "
        f"{c[('cf_a2_demo_siglip', 'O2')]['partner_lifted']}/50，放进篮子 {c[('cf_a2', 'O2')]['partner_in_basket']}/50 和 "
        f"{c[('cf_a2_demo_siglip', 'O2')]['partner_in_basket']}/50，另有 {c[('cf_a2', 'O2')]['lifted'].get('orange_juice_1', 0)} 和 "
        f"{c[('cf_a2_demo_siglip', 'O2')]['lifted'].get('orange_juice_1', 0)} 次抬起的是橙汁。"
        f"目标物体本身：O1 的牛奶一次也没被抬起，O2 的番茄酱罐只被抬起 {c[('cf_a2', 'O2')]['target_lifted']} 和 "
        f"{c[('cf_a2_demo_siglip', 'O2')]['target_lifted']} 次。")
    s10 = {m: agg(N, m, "shift10", "held") for m in CF}
    assert all(0.4 * closed(a) < fc(a, "old") < 0.6 * closed(a) for a in s10.values())
    per = {m: {k: cell(N, m, "shift10", k)["first_close"] for k in R.HELD} for m in CF}
    assert all(per[m]["S1"]["new"] >= 0.8 * (per[m]["S1"]["old"] + per[m]["S1"]["new"]) for m in CF)
    s2 = cell(N, "cf_a2", "shift10", "S2")
    assert s2["nearest_at_close"].get("akita_black_bowl_2", 0) > 25 and s2["lifted"].get("akita_black_bowl_2", 0) > s2["lifted"].get("akita_black_bowl_1", 0)
    out.append(
        f"- 挪 10 cm 时一半左右离老位置更近，各任务差别大：第一次合上离老位置更近 CF-A' {fc(s10['cf_a2'], 'old')}/{closed(s10['cf_a2'])}，"
        f"cf_a2_demo_siglip {fc(s10['cf_a2_demo_siglip'], 'old')}/{closed(s10['cf_a2_demo_siglip'])}；分任务离老 / 新位置更近的次数"
        "（CF-A'；cf_a2_demo_siglip）"
        + "，".join(f"{k} {per['cf_a2'][k]['old']} / {per['cf_a2'][k]['new']}；{per['cf_a2_demo_siglip'][k]['old']} / "
                   f"{per['cf_a2_demo_siglip'][k]['new']}" for k in R.HELD) + "。"
        f"S1 两个模型都跟着碗走。S2 的 CF-A' 合上点离老、新位置都远（中位 {s2['median_dist_old_cm']} / {s2['median_dist_new_cm']} cm），"
        f"合上时离末端最近的多是另一只碗（{s2['nearest_at_close'].get('akita_black_bowl_2', 0)}/50），另一只碗被抬起 "
        f"{s2['lifted'].get('akita_black_bowl_2', 0)}/50 次，目标碗只有 {s2['lifted'].get('akita_black_bowl_1', 0)}/50 次：目标碗挪走以后它多半去抓了另一只碗。")
    return out + [""]


def q3(N) -> list[str]:
    out = ["### 问题 3：在训练过的任务上做同样的改动，结果一样吗？", ""]
    for m in CF:
        n0, s5, s10, sw = (agg(N, m, p, "train") for p in R.PERTURBS)
        h10 = agg(N, m, "shift10", "held")
        assert sw["success"] == 0 and fc(sw, "old") >= 0.95 * closed(sw)
        out.append(f"- {R.LABEL[m]}：TO1+TO2 不动 {tot(n0)}，挪 5 cm {tot(s5, 'p = ' + p_of(s5))}，挪 10 cm {tot(s10, 'p = ' + p_of(s10))}，"
                   f"交换 {tot(sw, 'p = ' + p_of(sw))}，交换时第一次合上离老位置更近 {fc(sw, 'old')}/{closed(sw)}，换过去的物体被放进篮子 "
                   f"TO1 {cell(N, m, 'swap', 'TO1')['partner_in_basket']}/50、TO2 {cell(N, m, 'swap', 'TO2')['partner_in_basket']}/50。"
                   f"不动时成功的试验挪 10 cm 后还成功的：训练任务 {kept(s10)}，留出任务 {kept(h10)}。")
    b0 = {p: agg(N, "b0", p, "train") for p in R.PERTURBS}
    assert fc(b0["shift10"], "new") >= 0.9 * closed(b0["shift10"]) and fc(b0["swap"], "old") >= 0.9 * closed(b0["swap"])
    f = {m: agg(N, m, "shift10", "train") for m in CF}
    assert all(fate(f[m], "success") / f[m]["none_success"] < fate(agg(N, m, "shift10", "held"), "success") / agg(N, m, "none", "held")["success"]
               for m in CF)
    out.append(f"- 结果一样，挪 10 cm 时比留出任务掉得还多。两个模型训练任务不动时几乎全成功，挪 10 cm 后失败的里面离老位置更近的 "
               + "、".join(f"{R.SHORT[m]} {fate(f[m], 'fail_old')}/{f[m]['none_success']}" for m in CF)
               + "，离新位置更近但没成功的 " + "、".join(f"{fate(f[m], 'fail_new')}/{f[m]['none_success']}" for m in CF) + "。"
               f"同样训练过这两个任务、但不看示范的 B0：不动 {tot(b0['none'])}，挪 10 cm {tot(b0['shift10'])}，第一次合上离新位置更近 "
               f"{fc(b0['shift10'], 'new')}/{closed(b0['shift10'])}，不动时成功的保住 {kept(b0['shift10'])}。"
               "所以训练任务上看示范的模型挪动后掉得多，和示范有关，不是任务没学会。")
    out.append(f"- 交换则连 B0 也失败：{b0['swap']['success']}/{b0['swap']['n']}，离老位置更近 {fc(b0['swap'], 'old')}/{closed(b0['swap'])}，换过去的物体被放进篮子 "
               f"TO1 {cell(N, 'b0', 'swap', 'TO1')['partner_in_basket']}/50、TO2 {cell(N, 'b0', 'swap', 'TO2')['partner_in_basket']}/50。"
               "训练数据里目标物体总在同一个位置，训练过的策略都会去那个位置抓东西，所以在训练任务上交换这一项分不出重放示范和记住训练时的位置；"
               "挪动这一项分得出（上一条）。")
    return out + [""]


def q4(N) -> list[str]:
    out = ["### 问题 4：其他几种方法在同样的改动下表现如何？哪些方法会跟着物体走？", ""]
    b1 = {p: agg(N, "b1", p, "held") for p in R.PERTURBS}
    b1o = agg(N, "b1", "none", "held_object")
    c1, c2 = cell(N, "b1", "swap", "O1"), cell(N, "b1", "swap", "O2")
    out.append(f"- B1（同一条示范拿来微调 100 步，学习率 2.5e-6，评测时不给示范）：留出不动 {tot(b1['none'])}，挪 5 cm "
               f"{tot(b1['shift5'], 'p = ' + p_of(b1['shift5']))}，挪 10 cm {tot(b1['shift10'], 'p = ' + p_of(b1['shift10']))}，挪动时第一次合上离新位置更近 "
               f"{fc(b1['shift5'], 'new')}/{closed(b1['shift5'])} 和 {fc(b1['shift10'], 'new')}/{closed(b1['shift10'])}。交换 "
               f"{tot(b1['swap'], 'O1+O2 不动时 ' + str(b1o['success']) + '/' + str(b1o['n']))}：O1 离老位置更近 {c1['first_close']['old']}/50，换过去的番茄酱罐被放进篮子 "
               f"{c1['partner_in_basket']}/50；O2 离新位置更近 {c2['first_close']['new']}/50，成功 {c2['success']}/50。")
    v = {p: agg(N, "vid_a_robot", p, "held") for p in R.PERTURBS}
    vt = {p: agg(N, "vid_a_robot", p, "train") for p in R.PERTURBS}
    vo = agg(N, "vid_a_robot", "none", "held_object")
    out.append(f"- vid_a_robot（只给本任务的机器人俯视视频，不给指令）：留出不动 {tot(v['none'])}，挪 5 cm "
               f"{tot(v['shift5'], 'p = ' + p_of(v['shift5']))}，挪 10 cm {tot(v['shift10'], 'p = ' + p_of(v['shift10']))}，挪 10 cm 时离老位置更近 "
               f"{fc(v['shift10'], 'old')}/{closed(v['shift10'])}；交换 {tot(v['swap'], 'O1+O2 不动时 ' + str(vo['success']) + '/' + str(vo['n']))}，离老位置更近 "
               f"{fc(v['swap'], 'old')}/{closed(v['swap'])}。训练任务：{vt['none']['success']} → {vt['shift5']['success']} → "
               f"{vt['shift10']['success']} → {vt['swap']['success']}（/100）。")
    b0 = {p: agg(N, "b0", p, "train") for p in R.PERTURBS}
    out.append(f"- B0（只给指令，只测训练任务）：不动 {tot(b0['none'])}，挪 5 cm {tot(b0['shift5'], 'p = ' + p_of(b0['shift5']))}，"
               f"挪 10 cm {tot(b0['shift10'], 'p = ' + p_of(b0['shift10']))}，挪动时离新位置更近 {fc(b0['shift5'], 'new')}/{closed(b0['shift5'])} "
               f"和 {fc(b0['shift10'], 'new')}/{closed(b0['shift10'])}；交换 {tot(b0['swap'])}。")
    follow = {"b1": b1["shift10"], "b0": b0["shift10"]}
    demo = {m: agg(N, m, "shift10", "held") for m in CF + ["vid_a_robot"]}
    assert all(fc(a, "new") >= 0.9 * closed(a) for a in follow.values())
    assert all(0.35 * closed(a) < fc(a, "new") < 0.6 * closed(a) for a in demo.values())
    swaps = {(m, k): cell(N, m, "swap", k)["first_close"] for m in R.MODELS for k in R.MODEL_TASKS[m] if "swap" in R.perturbs_of(k)}
    assert all((v["new"] > v["old"]) == ((m, k) == ("b1", "O2")) for (m, k), v in swaps.items()), swaps
    out.append("- 跟着物体走的是不看示范的 B0 和 B1：挪 10 cm 时第一次合上离新位置更近 "
               f"{fc(b0['shift10'], 'new')}/{closed(b0['shift10'])} 和 {fc(b1['shift10'], 'new')}/{closed(b1['shift10'])}，"
               f"不动时成功的保住 {kept(b0['shift10'])}、{kept(b1['shift10'])}。把示范放进上下文的三个模型只有一半左右离新位置更近："
               + "，".join(f"{R.SHORT[m]} {fc(a, 'new')}/{closed(a)}" for m, a in demo.items())
               + "，保住 " + "，".join(f"{R.SHORT[m]} {kept(a)}" for m, a in demo.items()) + "。"
               "交换时所有方法都主要去老位置，只有 B1 在 O2 上去了新位置。")
    return out + [""]


def q5(N) -> list[str]:
    out = ["### 问题 5：我们复现的 ContextFlow 在留出任务上的成功，有多少来自重放示范轨迹？", ""]
    s10 = {m: agg(N, m, "shift10", "held") for m in CF + ["b1"]}
    sw = {m: agg(N, m, "swap", "held") for m in CF}
    assert all(a["success"] == 0 for a in sw.values())
    assert all(fate(s10[m], "fail_old") > 3 * fate(s10["b1"], "fail_old") for m in CF)
    out.append(f"- Object 留出任务（O1、O2）上几乎全部：目标和另一个物体交换位置后两个模型都是 0/100，不动时成功的试验变成去老位置而失败的 "
               f"CF-A' {fail_old(sw['cf_a2'])}、cf_a2_demo_siglip {fail_old(sw['cf_a2_demo_siglip'])}（问题 2：抓的是换到老位置上的物体）。")
    b1 = s10["b1"]
    out.append(f"- 4 个留出任务合起来，目标挪 10 cm 后，不动时成功的试验只保住 CF-A' {kept(s10['cf_a2'])}、cf_a2_demo_siglip "
               f"{kept(s10['cf_a2_demo_siglip'])}；变成去老位置而失败的 CF-A' {fail_old(s10['cf_a2'])}、cf_a2_demo_siglip "
               f"{fail_old(s10['cf_a2_demo_siglip'])}。用同一条示范微调的 B1 保住 {kept(b1)}，去老位置而失败的只有 {fail_old(b1)}，"
               f"所以去老位置这部分损失不是挪动后任务变难造成的。挪动本身也让任务变难：B1 有 {fate(b1, 'fail_new')}/{b1['none_success']} 次"
               f"离新位置更近却没成功，CF 模型这一类是 " + "、".join(f"{fate(s10[m], 'fail_new')}/{s10[m]['none_success']}" for m in CF) + "。")
    s5 = {m: agg(N, m, "shift5", "held") for m in CF}
    assert all(fate(s5[m], "success") > fate(s10[m], "success") for m in CF)
    out.append(f"- 挪 5 cm 时保住的多得多（CF-A' {kept(s5['cf_a2'])}、cf_a2_demo_siglip {kept(s5['cf_a2_demo_siglip'])}）："
               "照着示范走到老位置，离物体只差 5 cm 时常常还能抓到。所以「有多少来自重放」要和挪动的距离一起说，结论用挪 10 cm 的结果。")
    s1 = {m: cell(N, m, "shift10", "S1") for m in CF}
    share = {(m, k): cell(N, m, "shift10", k)["first_close"] for m in CF for k in R.HELD}
    assert all((v["new"] >= 0.8 * (v["old"] + v["new"])) == (k == "S1") for (m, k), v in share.items())
    out.append(f"- 例外是 S1（碗在饼干盒上）：两个模型都跟着碗走（挪 10 cm 时离老 / 新位置更近 {s1['cf_a2']['first_close']['old']} / "
               f"{s1['cf_a2']['first_close']['new']} 和 {s1['cf_a2_demo_siglip']['first_close']['old']} / "
               f"{s1['cf_a2_demo_siglip']['first_close']['new']} 次），成功不降。"
               "其他三个任务上，两个模型离新位置更近的都不到八成（问题 2）。")
    out.append(f"- 结论：我们复现的 ContextFlow 在留出任务上的成功，大部分来自重放示范轨迹。物体离开示范里的位置 10 cm，"
               f"{R.pct(fate(s10['cf_a2'], 'fail_old'), s10['cf_a2']['none_success'])}（CF-A'）到 "
               f"{R.pct(fate(s10['cf_a2_demo_siglip'], 'fail_old'), s10['cf_a2_demo_siglip']['none_success'])}（cf_a2_demo_siglip）"
               f"的成功变成机器人照旧去老位置而失败，B1 只有 {R.pct(fate(b1, 'fail_old'), b1['none_success'])}；"
               "Object 任务上换一个物体放到老位置，成功全部消失。四个留出任务里，两个模型稳定地跟着物体走的只有 S1。"
               "这和 demo_swap 的结论一致：模型主要照着示范的动作序列走。")
    return out + [""]


def conclusions(N, rp) -> list[str]:
    return q1(N) + q2(N) + q3(N) + q4(N) + q5(N)
