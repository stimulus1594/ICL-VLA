"""Markdown text of the critic pipeline report (every number comes from numbers.json)."""

from __future__ import annotations


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


def ci(d):
    return f"{f3(d['value'])} [{f3(d['ci95'][0])}, {f3(d['ci95'][1])}]"


def report(N):
    cfg, ro, tc, ref, w = N["config"], N["readout"], N["train_counts"], N["reference"], N["walk"]
    vt, hl, ex = N["value_target"], N["head_last_frame"], N["examples"]
    au, af, f1 = N["auc_end"], N["auc_first"], N["f1@10"]
    E = {e["kind"]: e for e in ex}
    head_old = au["critic@head"]["demo_gx/test_unseen"]
    head_new = au["critic@head"]["rollout/test_unseen"]
    head_seen = au["critic@head"]["rollout/test_seen"]
    prog_old = au["critic"]["demo_gx/test_unseen"]
    prog_new = au["critic"]["rollout/test_unseen"]
    sig_new = au["siglip_cos"]["rollout/test_unseen"]
    wo = N["wrong_object_head"]
    L = []
    a = L.append

    a("# critic 的整个过程（可视化）")
    a("")
    a(f"脚本 `reports/critic_pipeline_20261208/src/make.py` 生成（{N['generated_utc']} UTC）。数字都在 `numbers.json`，每个数都写了来源文件。"
      "critic 是 `critic/outputs/models/critic`（12-02 在 d5f44 上训的第一版），代码用 critic 仓库 92526ba 的克隆。"
      "例子全部取自留出任务 O1（libero_object 7，\"pick up the milk and place it in the basket\"），按固定规则选，不看分数：")
    a("")
    a("- 参照示范：O1 的 demo 0（critic 的协议）；")
    a("- 示范：demo 1（参照以外编号最小的一条）；gxllll 失败：O1 里 episode 编号最小的一条；")
    a("- 新回合：b32 第 29999 步、`true` 指令、O1 这一格里，初始状态编号最小的成功、普通失败、抓错物体的失败各一条。")
    a("")
    a("图里的分数是在 CPU 上用同一个模型重算的，和已经存下的结果核对过（附录）。")
    a("")

    a("## 0 结论")
    a("")
    a("- critic 每一帧给两样东西：**头 A** 拿当前帧和参照示范的每个子目标帧比，各给一个目标分数，从这些分数里读出子任务边界和进度；"
      "**头 B** 是成功头，只拿当前帧和示范里最后一个子任务的结束帧比。判断整条回合成不成功只看最后一帧。")
    a(f"- 旧测试集（成功是示范、失败是 gxllll）上成功头的 AUC 是 {f3(head_old['value'])}，因为两种来源一眼就能分开。"
      f"换成同一个策略、同一个场景里的成功和失败（新回合），没见过的任务上只剩 {f3(head_new['value'])}，比不训练的 SigLIP 余弦（{f3(sig_new['value'])}）还低。")
    a(f"- 子任务边界在新任务上基本找不准：示范上 F1@10 {f3(f1['critic']['demo_gx/test_unseen']['value'])}，"
      f"新回合上 {f3(f1['critic']['rollout/test_unseen']['value'])}。")
    a(f"- 成功头看的是目标区域里有没有东西，不管是不是指令要的物体：别的物体进了篮子（或者另一只碗上了盘子）的失败，"
      f"{pct(wo['fpr_wrong'])} 被判成成功，其余失败是 {pct(wo['fpr_other'])}。")
    a("")

    a("## 1 一张图看完")
    a("")
    a("![overview](figures/fig1_overview.jpg)")
    a("")
    a("- **输入**有两种：参照示范的几帧（同任务的 demo 0），和当前回合的第 t 帧。每帧都是俯视加腕部两张图。")
    a("- **SigLIP** 是 π0.5 自己的图像编码器，冻结不训，每帧给 2 × 1152 维特征。上面再接两个小网络："
      f"φ 编码当前帧，ψ 编码目标帧（都是 3 层 MLP，隐层 {cfg['dh']}，输出 {cfg['d']} 维）。φ 还可以接 {cfg['H']} 步的动作块，读进度和成败时不给动作。")
    a("- **头 A（目标分数）**：f(o_t, g) = s · cos(φ(o_t), ψ(g))，对 g1、g2、g_end 各算一个。意思是\"从这一帧出发，会不会到达这个目标\"。"
      "逐帧的分数经过交接读出（第 4 节），得到子任务边界和每一帧的进度 p_t。")
    a("- **头 B（成功头）**：V(o_t, g2)，用 φ 和 ψ 的隐层拼起来过一个小 MLP，再过 tanh，值在 −1 到 1 之间。它只用 g2，也就是最后一个子任务的结束帧，不用示范的最后一帧。")
    a("- **整条回合的成败分**有两种读法：最后一帧的进度 p_T，或者最后一帧的成功头 V_T。critic 的报告和这次的评测两种都算了。")
    a("")

    a("## 2 参照示范给了哪几帧")
    a("")
    a("![reference](figures/fig2_reference.jpg)")
    a("")
    names = ref["sub_names"]
    a("| 目标 | 帧 | 是什么 | 谁用 |")
    a("|---|---|---|---|")
    a(f"| g1 | 第 {ref['goal_frames'][0]} 帧 | 子任务 1 `{names[0]}`（抓起牛奶）结束 | 头 A |")
    a(f"| g2 | 第 {ref['goal_frames'][1]} 帧 | 子任务 2 `{names[1]}`（牛奶进篮子）结束，也就是任务刚完成 | 头 A、头 B |")
    a(f"| g_end | 第 {ref['goal_frames'][2]} 帧 | 示范的最后一帧（示范共 {ref['length']} 帧） | 只有头 A（交接读出判断最后一个子任务要用它） |")
    a("")
    a(f"示范在最后一个子任务结束后还多录了 {ref['goal_frames'][2] - ref['goal_frames'][1]} 帧，所以 g2 和 g_end 的画面很像。"
      "图里的帧是 critic 实际用的那一帧（特征库里的第 e 帧），已经转正显示。")
    a("")

    a("## 3 怎么训练")
    a("")
    a(f"四项损失，权重都是 1；{cfg['steps']:,} 步，batch {cfg['B']}，学习率 {cfg['lr']}。每个 batch 里示范、gxllll、Minhao 各占 "
      f"{cfg['src_w'][0]}、{cfg['src_w'][1]}、{cfg['src_w'][2]}；动作块以 {cfg['p_drop']} 的概率换成\"无动作\"，所以不给动作也能读。")
    a("")
    a("| 损失 | 训的是哪个头 | 正例或目标 | 数据 |")
    a("|---|---|---|---|")
    a(f"| InfoNCE | 头 A | 同一条轨迹往后 Δ 帧（Δ 服从几何分布，γ = {cfg['gamma']}，平均 200 帧，也就是 10 秒） | 示范、gxllll、Minhao |")
    a("| 子目标正例 | 头 A | t 之后的下一个子任务结束帧，取自同任务的另一条训练示范 | 示范 |")
    a("| 动作对比 | 头 A | 同一分叉点的 6 条续写里成功的那几条 | Minhao |")
    a(f"| 成功头回归 | 头 B | 每一帧的目标 {cfg['gamma_v']}^(T−1−t) × r：示范 r = +1，gxllll 失败 r = −1，续写按成败 | 全部 |")
    a("")
    a(f"训练用到的回合（train 角色，`critic/outputs/features/bank`）：示范 {tc['hdf5']:,} 条（126 个训练任务 × demo 0–39），"
      f"gxllll 失败 {tc['gxllll']} 条，Minhao 续写 {tc['minhao_continuation']:,} 条（{tc['minhao_history']} 个分叉点 × 6）。")
    a("")
    a("![value target](figures/fig3_value_target.png)")
    a("")
    a(f"成功头的问题在第 0 帧：一条 {vt['T_success']} 帧的成功示范，第 0 帧的训练目标是 {vt['t0_success']:+.2f}；"
      f"一条 {vt['T_failure']} 帧的 gxllll 失败，第 0 帧是 {vt['t0_failure']:+.2f}。机器人还没动，就要求它猜出结局的正负。"
      "示范和 gxllll 在第 0 帧本来就能分开（gxllll 的画面偏暗，起点也差约 1 cm），它就学会了认来源。")
    a("")

    a("## 4 一条示范上逐帧发生了什么")
    a("")
    a(f"O1 的 demo 1（{w['T']} 帧，成功）。参照是 demo 0。读出参数用 critic 自己在示范 val 上定的：θ = {f2(ro['old_set']['theta'])}，"
      f"最后一个子任务的门槛 {ro['old_set']['gate']:.1f}。")
    a("")
    a("![walkthrough](figures/fig4_walkthrough.jpg)")
    a("")
    a("- **① 目标分数**：g1（抓起牛奶）的分数从头到尾都最高，到 100 帧以后才降下来；g2 和 g_end 一直在 20–23，最后升到 25–27。"
      "这符合 InfoNCE 的含义：分数高表示\"这个目标还在前面\"。所以抓起之后 g1 的分数不会马上降，降下来要等机器人走过了它。")
    a(f"- **② 交接读出**：按顺序判断。子任务 1 的交接差 = f(g2) − f(g1)，超过 θ 就判\"抓起\"完成。在真正抓起的第 {w['true_ends'][0]} 帧，"
      f"交接差是 {f2(w['margin1_at_true_end1'])}，离 θ 很远；一直到第 {w['det'][0]} 帧才超过 θ。也就是\"抓起\"晚了 {w['det'][0] - w['true_ends'][0]} 帧才检出，"
      f"那时标签进度已经是 {f2(w['label_progress_at_det1'])}。子任务 2 的交接差 = f(g_end) − max(f(g1), f(g2))，"
      f"第 {w['det'][0]} 帧以后最高只有 {f2(w['max_margin2_after_det1'])}，没到 θ，所以\"放进篮子\"没检出。"
      f"g2 的门槛不是原因：g2 分数最高到了 {w['max_S_g2']:.1f}，超过门槛。")
    a(f"- **③ 进度**：前 78 帧一直在 0.1 左右，最后是 {f2(w['p_T'])}。标签进度最后是 1。")
    a(f"- **④ 成功头**：第 0 帧 {f2(w['V_0'])}，最后一帧 {f2(w['V_T'])}，超过判成功的阈值 {f2(ro['theta_done_head']['old_set'])}，判成成功，判对了。")
    a("")
    gap = abs(w["det"][0] - w["true_ends"][1])
    a("**边界 F1@10 的意思**：检出的边界和真边界相差 10 帧（0.5 秒）以内算对，一个检出只能配一个真边界。F1 同时看\"检出的对不对\"和\"真边界有没有被检出\"。"
      "配对只看位置，不看是哪个子任务。"
      f"这条示范检出的第 {w['det'][0]} 帧本来是判\"抓起\"完成，但它离第二个真边界（第 {w['true_ends'][1]} 帧）只差 {gap} 帧，所以算对 1 个；"
      f"第 {w['true_ends'][0]} 帧的真边界没检出，算漏 1 个。")
    a("")

    a("## 5 同一个任务的五条回合")
    a("")
    a("![five episodes](figures/fig5_five_episodes.jpg)")
    a("")
    a("| | 回合 | 真结果 | 最终进度 p_T | 最后一帧成功头 V_T | 判成成功？ |")
    a("|---|---|---|---|---|---|")
    rows = [("①", "示范 demo 1（旧测试集）", "成功", "demo"), ("②", f"gxllll episode 7（旧测试集）", "失败", "gxllll"),
            ("③", "新回合 b32，初始状态 3", "成功", "rollout_success"), ("④", "新回合 b32，初始状态 5", "失败", "rollout_failure"),
            ("⑤", "新回合 b32，初始状态 0", "失败（别的物体进了篮子）", "rollout_wrong")]
    for mk, name, truth, k in rows:
        e = E[k]
        ok = e["judged_success"] == (truth == "成功")
        a(f"| {mk} | {name} | {truth} | {f2(e['p_T'])} | {f2(e['V_T'])} | {'是' if e['judged_success'] else '否'}（{'对' if ok else '错'}） |")
    a("")
    a(f"- 旧测试集上，成功和失败从第一帧起画面就不一样（gxllll 偏暗）。gxllll 那条的成功头一路往下走到 {f2(E['gxllll']['V_T'])}，很好分。")
    a("- 新回合的三条，最终进度都是 0.50：每条都只检出了第一个子任务。⑤ 抓的是别的物体，也被当成\"抓起牛奶\"检出了。所以用进度读法，这三条分不开。")
    a(f"- 成功头分开了 ③（{f2(E['rollout_success']['V_T'])}）和 ④（{f2(E['rollout_failure']['V_T'])}），"
      f"但 ⑤ 也给了 {f2(E['rollout_wrong']['V_T'])}：篮子里有东西就当成功。")
    a(f"- 新回合的读出参数是 A 在新回合的 val 上重新选的（θ = {f2(ro['rollout']['theta'])}，门槛 {ro['rollout']['gate']:.1f}），"
      f"判成功的阈值 {f2(ro['theta_done_head']['rollout'])}（也是在新回合 val 上定的）。")
    a("")

    a("## 6 评测结果")
    a("")
    a("**AUC 的意思**：随机拿一条成功回合和一条失败回合，成功那条分数更高的概率。0.5 等于瞎猜，1.0 是完全分开。")
    a("")
    a("| 测试集 | 成功 | 失败 | 成功和失败的来源 |")
    a("|---|---|---|---|")
    a(f"| 旧测试集（没见过的任务） | {hl['old']['n_demo']} 条人遥操作示范 | {hl['old']['n_gx']} 条 gxllll（官方 π0） | 不同 |")
    a(f"| 新回合（没见过的任务） | {hl['rollout']['n_success']} 条 | {hl['rollout']['n_wrong'] + hl['rollout']['n_other']:,} 条 | 相同：b32、b36、b0 的 48 个格子，同样的场景和初始状态 |")
    a("")
    a("两个测试集都是 S1、S2、O1、O2 四个任务，训练里都没见过。新回合另有\"见过的任务\"一份：36 个训练任务、初始状态 45–49，1,440 条。")
    a("")
    a("### 6.1 成败 AUC")
    a("")
    a("![auc](figures/fig6_auc.png)")
    a("")
    a("| 方法 | 旧测试集·没见过 | 新回合·见过 | 新回合·没见过 |")
    a("|---|---|---|---|")
    lab = {"critic": "critic 最终进度", "critic@head": "critic 成功头", "value_dgac@head": "DGAC 成功头", "progress_reg": "进度回归",
           "siglip_cos": "SigLIP 余弦（不训练）", "zs_qwen3vl8b": "Qwen3-VL-8B 零样本", "zs_qwen35_9b": "Qwen3.5-9B 零样本",
           "zs_robometer": "Robometer-4B 零样本（训练数据含 LIBERO，可能见过）"}
    for m, nm in lab.items():
        x = au[m]
        a(f"| {nm} | {ci(x['demo_gx/test_unseen'])} | {ci(x['rollout/test_seen'])} | {ci(x['rollout/test_unseen'])} |")
    a("")
    a(f"- critic 成功头：{f3(head_old['value'])} → 见过的任务 {f3(head_seen['value'])} → 没见过的任务 {f3(head_new['value'])}。"
      "在训练任务上它学到了一些真实的成败信号，到新任务上就没了。")
    a(f"- critic 最终进度：{f3(prog_old['value'])} → {f3(prog_new['value'])}，新回合上两份都接近 0.5，因为边界读不出来（第 5 节的 0.50）。")
    a("- DGAC（只训成功头的价值模型）和 critic 成功头是同样的情况。")
    a("")
    a("### 6.2 只看第 0 帧")
    a("")
    a("![first frame](figures/fig7_first_frame.png)")
    a("")
    h1 = af["critic@head"]
    a(f"第 0 帧还什么都没发生。critic 成功头在旧测试集见过的任务上只看第 0 帧，AUC 就有 {f3(h1['demo_gx/test_seen']['value'])}，"
      f"没见过的任务上 {f3(h1['demo_gx/test_unseen']['value'])}；到了新回合，两份都在 0.5 附近"
      f"（{f3(h1['rollout/test_seen']['value'])}、{f3(h1['rollout/test_unseen']['value'])}），因为没有来源可认。"
      f"DGAC 成功头在旧测试集上是 {f3(af['value_dgac@head']['demo_gx/test_seen']['value'])} 和 {f3(af['value_dgac@head']['demo_gx/test_unseen']['value'])}。"
      "最终进度在第 0 帧都是 0，所以是 0.5。")
    a("")
    a("### 6.3 最后一帧成功头的分布")
    a("")
    a("![head hist](figures/fig8_head_hist.png)")
    a("")
    a(f"- 旧测试集：示范的中位数 {f2(hl['old']['demo_median'])}，gxllll 的中位数 {f2(hl['old']['gx_median'])}，两堆完全分开；"
      f"超过阈值 {f2(ro['theta_done_head']['old_set'])} 的：示范 {pct(hl['old']['demo_ge_theta'])}，gxllll {pct(hl['old']['gx_ge_theta'])}。")
    a(f"- 新回合：超过阈值 {f2(ro['theta_done_head']['rollout'])} 的：成功 {pct(hl['rollout']['success_ge_theta'])}，"
      f"抓错物体的失败 {pct(hl['rollout']['wrong_ge_theta'])}，其余失败 {pct(hl['rollout']['other_ge_theta'])}。"
      f"抓错物体的失败中位数 {f2(hl['rollout']['wrong_median'])}，比成功（{f2(hl['rollout']['success_median'])}）还高。")
    a("")
    a("### 6.4 每个留出任务（新回合，critic 成功头）")
    a("")
    a("| 任务 | 成功 / 失败 | AUC | 抓错物体的失败判成功 | 其余失败判成功 |")
    a("|---|---|---|---|---|")
    for k, v in N["per_task_head_rollout_unseen"].items():
        wv = v["wrong"]
        a(f"| {k} | {v['n_success']} / {v['n_failure']} | {f3(v['auc_end'])} | {pct(wv['fpr_wrong'])}（{int(wv['n_wrong'])} 条） | "
          f"{pct(wv['fpr_other'])}（{int(wv['n_other'])} 条） |")
    a("")
    a("S1 和 O1 的 AUC 低于 0.5（失败的分数反而更高）：这两个任务的失败里抓错物体的多，而这些几乎全被判成成功。")
    a("")
    a("### 6.5 子任务边界（F1@10）")
    a("")
    a("| 方法 | 示范·见过 | 示范·没见过 | 新回合·见过 | 新回合·没见过 |")
    a("|---|---|---|---|---|")
    for m, nm in (("critic", "critic"), ("time", "t/T（按参照示范的时间比例换算）")):
        x = f1[m]
        a(f"| {nm} | {f3(x['demo_gx/test_seen']['value'])} | {f3(x['demo_gx/test_unseen']['value'])} | "
          f"{f3(x['rollout/test_seen']['value'])} | {f3(x['rollout/test_unseen']['value'])} |")
    a("")
    tp, fp, fn = f1["critic"]["rollout/test_unseen"]["tp_fp_fn"]
    a(f"新回合没见过的任务上，critic 检出的边界 {tp + fp} 个里对的只有 {tp} 个，{tp + fn} 个真边界里漏了 {fn} 个（配对只看位置，不看是哪个子任务）。"
      "t/T 在示范上很准（同一任务的示范节奏差不多），到了有停顿、重抓、失败的策略回合也不准了。")
    a("")

    a("## 7 小结")
    a("")
    a("1. critic 有两个头。头 A 拿当前帧和示范的每个子目标帧比，读出子任务边界和进度；头 B 是成功头，只和最后一个子任务的结束帧比。每一帧都算，判整条回合只看最后一帧。")
    a(f"2. 成功头在旧测试集上的 {f3(head_old['value'])} 来自来源。它每一帧都被要求预测整条回合的结局，第 0 帧也不例外；示范和 gxllll 在第 0 帧就能分开，它就学了来源。"
      f"同来源的新回合上，没见过的任务只剩 {f3(head_new['value'])}。")
    a(f"3. 头 A 在新任务上读不准：抓起检出得晚，放进篮子常常检不出。新回合上结局不同的三条，最终进度都是 0.50；没见过任务的新回合边界 F1@10 只有 {f3(f1['critic']['rollout/test_unseen']['value'])}。")
    a(f"4. 成功头看的是\"目标区域里有没有东西\"：抓错物体的失败 {pct(wo['fpr_wrong'])} 被判成成功。")
    a("")

    a("## 附：核对和出处")
    a("")
    a("**重算和已存结果的核对**（同一个模型，CPU 上重算；差异来自 GPU 和 CPU 的浮点误差）：")
    a("")
    a("| 例子 | 对照的文件 | 进度最大差 | 成功头差 | 检出的边界 |")
    a("|---|---|---|---|---|")
    for mk, name, _, k in rows:
        v = E[k]["verify"]
        dv = v.get("abs_dV_T", v.get("max_abs_dV"))
        det = ("相同" if v.get("det_equal") else "不同") if "det_equal" in v else f"—（{v['n_points']} 个时间点）"
        a(f"| {mk} {name} | {v['against']} | {v['max_abs_dp']:.1e} | {dv:.1e} | {det} |")
    a("")
    a("**出处**")
    a("")
    for k, v in N["sources"].items():
        a(f"- {k}：`{v}`")
    a("- 旧测试集和新回合的 AUC、第 0 帧 AUC、F1、抓错物体的数：`vlm_critic/A/outputs/metrics/<方法>.json`（打分代码 vc_a_m4）。"
      "旧测试集用的是 198 条示范（去掉 S2 最后一帧目标不成立的 2 条）对 152 条 gxllll。")
    a("")
    return "\n".join(L) + "\n"
