"""Markdown of the retrieval report. Every decimal printed here is registered in common.N (stats.compute)."""

from __future__ import annotations

import data as D
from common import N, pct


def _lagrow(name: str, d: dict) -> str:
    return (f"| {name} | {d['n']:,} | {d['median']:+.0f} | {d['p10']:+.0f} / {d['p90']:+.0f} | "
            f"{pct(d['overlap'])} | {pct(d['behind50'])} |")


def build(fig: dict, S: dict) -> str:
    sc = S["succ"]
    tr = S["train"]
    rc = S["recall"]
    V, G, G8 = S["runs"]["r3_vlm"], S["runs"]["r3_gt"], S["runs"]["r3_gt8"]
    CV, CG, CG8, C1 = S["close"]["r3_vlm"], S["close"]["r3_gt"], S["close"]["r3_gt8"], S["close"]["r1"]
    SV, SG = S["switch_demos"]["r3_vlm"], S["switch_demos"]["r3_gt"]
    ex = S["train_ex"]
    q0, d1, d2, d3 = ex["cols"]
    mx = S["mining_ex"]["rows"]
    pair = S["pair"]
    thr = S["thr_rule"]
    film = fig["film_info"]
    sw = fig["switch_info"]
    fv, fg, f1 = film["trials"]["r3_vlm"], film["trials"]["r3_gt"], film["trials"]["r1"]
    qv, qg = film["qs"]["r3_vlm"], film["qs"]["r3_gt"]
    sw_t = sw["trial"]
    swq = next(q for q in sw["cols"] if q["step"] == sw_t["first_tsub_change"])
    swd = [dd for st, k, dd in sw["descs"] if st == sw_t["first_tsub_change"]]
    ex_task = D.task_label(*fig["film_example"][:2])
    sw_task = D.task_label(*fig["switch_example"][:2])
    vlm_switch_steps = "、".join(f"第 {k} 步 {v} 次" for k, v in CV["switch_steps"].items())
    gt_switch_steps = "、".join(f"第 {k} 步 {v} 次" for k, v in CG["switch_steps"].items())
    gt_reuse_steps = max(s for s, q in qg.items() if not q["now"] and q["pointer"] == 0)
    v_last = max(qv)

    L = []
    a = L.append
    a("# R3（ICI-VLA）的检索：怎么做、怎么检测、闭环里出了什么问题")
    a("")
    a("> 2026-12-09。数据来自 r5hcz 上 ICI-VLA 会话的 `ici_vla/data/` 和 `ici_vla/outputs/`，只读，没有导入它的代码"
      "（附录 B 说明了怎样核对重写的部分和原代码一致）。报告里的每个数都在 `numbers.json` 里，带来源文件。"
      "例子都按事先写定的规则挑选（见各图说明），不是按结果挑的。")
    a("")
    a("## 0. 结论")
    a("")
    a(f"1. **离线检测正常。** RD-Encoder 的 Recall@1 / @5 从原始的 {100 * rc['raw1']:.1f} / {100 * rc['raw5']:.1f} "
      f"提到 {100 * rc['r1_1']:.1f} / {100 * rc['r1_5']:.1f}（论文在 RoboTwin 上是 70.8 / 90.1，基准不同）。"
      f"训练用的检索里，第 1 名来自同一任务的占 {pct(tr['same_task'][0], 2)}，同一任务、同一子任务的占 {pct(tr['same_key'][0])}。")
    a(f"2. **训练和测试的检索方式不一样。** 训练时每一帧单独检索，示范的起始帧和当前帧相差的中位数是 "
      f"{tr['lag']['median']:.0f} 帧，{pct(tr['lag']['overlap'])} 的示范和当前帧相差不到 25 帧（一段微示范的长度）。"
      f"测试时只在第一次查询、T_sub 变了、置信度低于 0.65 这三种情况下检索：R3 val 的 {V['n']} 次查询只检索了 "
      f"{V['now']} 次（{pct(V['now_frac'])}），其余沿用上一次的示范。全部查询里，示范比当前落后的中位数是 "
      f"{V['lag_all']['median']:.0f} 帧，相差不到 25 帧的只有 {pct(V['lag_all']['overlap'])}。")
    a(f"3. **置信度触发没有起作用。** val 里置信度最低 {V['conf_min']:.3f}，从没低于 0.65。"
      f"3 段示范都落后 100 帧以上时，置信度中位数 {V['conf_stale']:.3f}；都对齐时 {V['conf_aligned']:.3f}。"
      "置信度看不出示范已经过时。")
    a(f"4. **VLM 规划器换段太早，换段后策略马上合夹爪。** 40 次试验里有 {CV['n_switch']} 次换过段。其中 {CV['premature']} 次"
      f"第一次换段时夹爪还没合过，第一个子任务（抓）不可能已经完成。第一次换段拿到的新示范，{pct(SV['closed_first'])} "
      f"第 1 步就是合着的夹爪。{CV['n_switch']} 次里有 {CV['eq']} 次，策略正好在换段那一步第一次合夹爪。")
    a(f"5. **真值规划器不会过早换段，但示范落后更多。** 全部查询里和当前相差不到 25 帧的示范只有 "
      f"{pct(G['lag_all']['overlap'])}；第 50 步的查询全部沿用第 0 步的示范，落后 {G['early'][2]['median']:.0f} 帧。"
      f"成功 {sc['r3_gt'][0]}/40，和 VLM 规划器一样。每次只执行 8 步时，{pct(G8['reuse_frac'])} 的查询沿用旧示范，"
      f"成功 {sc['r3_gt8'][0]}/40。")
    a(f"6. **不看示范的 R1 是 {sc['r1'][0]}/40**，R3 是 {sc['r3_vlm'][0]}/40。目前最可疑的原因是：测试时给的示范和当前阶段对不上，"
      "而训练时模型只见过对齐的示范。这一点**还没有实验验证**。")
    a("7. **建议做两三次不用训练的 val**（第 7 节）：每次查询都检索（服务端阈值设成 1.01 就行），分别配真值规划器和 VLM 规划器；"
      f"再跑一次任务书规则给的阈值 {thr:.3f}。")
    a("")
    a("## 1. 背景")
    a("")
    a("三个策略的底座都是 Qwen3-VL-4B-Instruct，训练 4000 步、batch 64，输出都是 25 步 × 7 维 = 175 个 0–1000 的整数（R3 的训练细节见 "
      "`ici_vla/PROGRESS.md`）。")
    a("")
    a("| 模型 | 提示里的示范 | Subtask 行 | Target Action Masking |")
    a("|---|---|---|---|")
    a("| R1 | 无 | 无 | 开 |")
    a("| R2 | 3 段（检索） | 有 | 关 |")
    a("| R3 | 3 段（检索） | 有 | 开 |")
    a("")
    a("闭环 val 用 8 个训练任务，每个任务跑初始状态 40–44 共 5 次。两个诊断用同一个 R3 检查点：一个只把规划器换成真值，"
      "另一个在此基础上把每次执行的步数从 25 改成 8。R2 正在训练，还没有结果。")
    a("")
    a("| 运行 | 规划器 | 每次执行的步数 | 成功 |")
    a("|---|---|---|---|")
    a(f"| R1 val | 无 | 25 | **{sc['r1'][0]}/40** |")
    a(f"| R3 val | VLM（Qwen3-VL-8B） | 25 | **{sc['r3_vlm'][0]}/40** |")
    a(f"| R3 诊断 | 真值（仿真器判断） | 25 | {sc['r3_gt'][0]}/40 |")
    a(f"| R3 诊断 | 真值 | 8 | {sc['r3_gt8'][0]}/40 |")
    a("")
    a(f"R1 和 R3 val 按初始状态逐次配对：R3 成功的 {pair['both']} 次 R1 也成功；R1 另外多成功 {pair['r1_only']} 次；"
      f"R3 成功而 R1 失败的 {pair['r3_only']} 次。精确 McNemar p = {pair['p']:.1e}。")
    a("")
    a(f"![各任务的成功次数]({fig['fig_success']})")
    a("")
    a("*图 1：每个任务 5 次里成功几次。*")
    a("")
    a("## 2. 检索怎么做")
    a("")
    a("### 2.1 示范库")
    a("")
    a(f"- 每个训练任务按回合编号排序，取前 10 个回合，{S['lib']['tasks']} 个任务共 {S['lib']['eps']} 个回合。")
    a(f"- 每个回合从第 0 帧起每 25 帧切一段，叫“微示范”。共 {tr['n_library']:,} 段，平均每个任务 {S['lib']['per_task']:.1f} 段。")
    a("- 每段记下：任务指令 Task、开始帧所在子任务的名字 T_sub、开始帧的顶部和腕部画面、开始帧的 8 维状态、之后 25 步的动作。"
      "回合末尾不足 25 步的，用最后一个动作补齐。")
    a("- 子任务按夹爪指令的变化切分：夹爪开的段是接近和抓，合的段是搬运和放。名字由 Qwen3-VL-8B 起，"
      "例如 “pick up the ketchup”。")
    a("")
    a("### 2.2 查询怎么打分")
    a("")
    a("- 编码器是 RD-Encoder：Qwen3-VL-Embedding-2B，按论文的对比挖掘微调了 1 轮（第 3.1 节）。")
    a("- 输入：system 指令 “Represent this robot observation (task, current subtask, top and wrist camera images, robot "
      "state) for retrieving demonstration segments at the same stage of the same subtask.”，加顶部图、腕部图和文字 "
      "“Task / Subtask / State”。取最后一个 token 的隐状态，做 L2 归一化。")
    a("- 库里每段用它的开始帧编码，和查询是同一种输入。检索不用动作。")
    a("- 取余弦相似度最高的 3 段，按名次放进提示。")
    a("")
    a("### 2.3 训练时：每一帧单独检索")
    a("")
    a(f"策略训练划分的每一帧都是一个查询，共 {tr['n_queries']:,} 个。T_sub 用这一帧所在段的真值名字。"
      f"检索在训练前一次算好，用了 {tr['seconds']:.1f} 秒。所以训练时，每个样本的 3 段示范都是对这一帧检索出来的。")
    a("")
    a(f"![训练样本]({fig['fig_train']})")
    a("")
    a(f"*图 2：一个训练样本。挑选规则：TO2 策略训练划分的第一个回合（{ex['ep']}），取它第一次合夹爪"
      f"（第 {ex['first_close_ep']} 帧）之前 10 帧，也就是第 {ex['f']} 帧。*")
    a("")
    a(f"这个样本里，3 段示范都从第 {d1['f']} 帧开始，比当前帧晚 {-d1['lag']} 帧，余弦分别是 {d1['sim']:.3f}、{d2['sim']:.3f}、"
      f"{d3['sim']:.3f}。要预测的 25 步在第 {q0['close_at']} 步合夹爪；示范 1、2、3 分别在第 {d1['close_at']}、"
      f"{d2['close_at']}、{d3['close_at']} 步合。示范和目标处在差不多的阶段，模型可以照着示范的时机合夹爪。"
      "训练时绝大多数样本都是这样（第 3.3 节）。")
    a("")
    a("### 2.4 测试时：只在三种情况下检索")
    a("")
    a("| 情况 | 什么时候发生 |")
    a("|---|---|")
    a("| 第一次查询 | 每个回合的第 0 步 |")
    a("| T_sub 变了 | 规划器判断当前子任务完成，指针往前走一个 |")
    a("| 置信度低 | 上一次生成的数字 token 概率的平均低于阈值（论文的 0.65） |")
    a("")
    a("- 其余查询沿用上一次的 3 段示范。每次查询执行 25 步，所以一段示范每沿用一次，就比机器人落后 25 步。")
    a("- 子任务列表取这个任务库里第一个回合的子任务名字。指针只往前走。")
    a("- **VLM 规划器**：每次查询前，Qwen3-VL-8B 看当前画面和这个子任务开始时的画面，回答当前子任务完成了没有。")
    a("- **真值规划器**（诊断用）：仿真器判断任务要搬的物体被抓住了没有（连续 3 步），抓住就从“夹爪开的段”进到“夹爪合的段”；"
      "放开或目标谓词成立就进到下一段。")
    a("")
    a("## 3. 离线检测（M2 做过的）")
    a("")
    a("### 3.1 Recall@K")
    a("")
    a(f"- **查询**：离线 val 划分（每个训练任务按编号排序后位置 15–16 的回合，从 0 数）的 {rc['n_val']} 段微示范，"
      f"其中 {rc['n']} 段在库里有同一子任务的段，Recall 只算这 {rc['n']} 段。")
    a("- **真值**：库里同一子任务（同任务、同为回合里的第几个子任务）的段中，25 步末端位置轨迹 DTW 代价最小的那一段。"
      "末端位置按训练数据的范围归一化到 [0, 1]。真值事先定好，不随编码器变。")
    a(f"- **检索范围**：训练任务的整个库（{tr['n_library']:,} 段），不限定任务。")
    a("")
    a("| 编码器 | Recall@1 | Recall@5 |")
    a("|---|---|---|")
    a(f"| 原始 Qwen3-VL-Embedding-2B | {100 * rc['raw1']:.1f} | {100 * rc['raw5']:.1f} |")
    a(f"| 第 1 轮训练后（最终用的） | **{100 * rc['r1_1']:.1f}** | **{100 * rc['r1_5']:.1f}** |")
    a("| 论文，RoboTwin，原始 | 27.8 | 52.4 |")
    a("| 论文，RoboTwin，5 轮后 | 70.8 | 90.1 |")
    a("")
    a(f"![Recall]({fig['fig_recall']})")
    a("")
    a("*图 3：Recall@1 / @5。论文的数是另一个基准上的，只能看量级。*")
    a("")
    a(f"第 2 轮重新挖出的正例只有 {pct(rc['changed'])} 和第 1 轮不同，低于 {pct(rc['stop'], 0)} 的停止线，所以最终用第 1 轮的编码器。"
      f"原因是候选池（{rc['pool']} 段）限定在锚点自己的任务里，而每个任务的库只有约 {S['lib']['per_task']:.0f} 段，"
      "池几乎就是整个任务的库，按 DTW 选出的正例基本不随编码器变。")
    a("")
    a("### 3.2 挖掘的例子：编码器学的是“同一子任务的同一阶段”")
    a("")
    a(f"每个锚点（检索器训练划分的一段微示范，共 {rc['anchors']:,} 个）先按余弦从自己任务的库里取 {rc['pool']} 段当候选池。"
      f"池里同一子任务、DTW 最小的一段当正例；同一子任务、DTW 最大的最多 {rc['n_neg']} 段当难负例"
      f"（第 1 轮平均有 {rc['mean_same_key_negs']:.1f} 个，不够的用同任务的其他段补足）。"
      f"然后用 InfoNCE 训练，第 1 轮共 {rc['steps']} 步，loss 从 {rc['loss_first']:.2f} 降到 {rc['loss_last']:.2f}。")
    a("")
    a(f"![挖掘例子]({fig['fig_mining']})")
    a("")
    a("*图 4：挑选规则：`mined_round_1.json` 里第一个属于 TO2 的锚点，配上它的正例和前两个难负例。DTW 由本报告重算，"
      "正例的值和文件里记的完全相同。*")
    a("")
    a(f"锚点从回合第 {mx[0]['start']} 帧开始。正例也从第 {mx[1]['start']} 帧开始，DTW {mx[1]['dtw']:.3f}。"
      f"两个难负例属于同一子任务，但分别从第 {mx[2]['start']}、{mx[3]['start']} 帧开始，"
      f"DTW {mx[2]['dtw']:.3f}、{mx[3]['dtw']:.3f}。也就是说，编码器被专门训练成区分同一子任务里的不同阶段。"
      "检索要有用，前提是示范和当前处在同一阶段。")
    a("")
    a("### 3.3 训练用的检索")
    a("")
    a(f"![训练检索的统计]({fig['fig_train_stats']})")
    a("")
    a("*图 5：146,036 个训练查询的检索结果。*")
    a("")
    a(f"- 余弦平均值：第 1 名 {tr['cos'][0]:.3f}，第 2 名 {tr['cos'][1]:.3f}，第 3 名 {tr['cos'][2]:.3f}。")
    a(f"- 同一任务：{pct(tr['same_task'][0], 2)} / {pct(tr['same_task'][1], 2)} / {pct(tr['same_task'][2], 2)}。"
      f"同一任务、同一子任务：{pct(tr['same_key'][0])} / {pct(tr['same_key'][1])} / {pct(tr['same_key'][2])}。")
    a(f"- 库里 {tr['n_library']:,} 段用到了 {tr['used']:,} 段。")
    a(f"- 示范的起始帧和查询帧相差：中位数 {tr['lag']['median']:+.0f} 帧，10% / 90% 分位 {tr['lag']['p10']:+.0f} / "
      f"{tr['lag']['p90']:+.0f} 帧；{pct(tr['lag']['overlap'])} 相差不到 25 帧，只有 {pct(tr['lag']['behind50'])} "
      "落后 50 帧以上。")
    a("")
    a("### 3.4 这些检测没有覆盖的")
    a("")
    a("Recall 和训练检索的统计，查询都来自示范回合里的帧，T_sub 都是真值。闭环里，查询来自机器人自己的执行，"
      "T_sub 来自规划器，示范还会被沿用好几次。M3 之前没有检查过闭环里交给策略的示范是否合适。第 4 节补上这一项。")
    a("")
    a("## 4. 闭环里的检索")
    a("")
    a("下面的数都来自每次查询的记录（`task_XX.json` 的 `trials[].retrieval`，记了 T_sub、指针、检索到的 3 段、"
      "是否这次检索、原因、置信度），以及每次试验的记录（`task_XX.layout.json`：第一次合夹爪的步数、抬起的物体）。")
    a("")
    a("### 4.1 检索了几次")
    a("")
    a("| | R3，VLM 规划器 | R3，真值规划器 | R3，真值规划器，每次 8 步 |")
    a("|---|---|---|---|")
    a(f"| 查询次数 | {V['n']} | {G['n']} | {G8['n']:,} |")
    a(f"| 检索次数 | {V['now']}（{pct(V['now_frac'])}） | {G['now']}（{pct(G['now_frac'])}） | "
      f"{G8['now']}（{pct(G8['now_frac'])}） |")
    a(f"| 其中：第一次查询 | {V['first']} | {G['first']} | {G8['first']} |")
    a(f"| 其中：T_sub 变了 | {V['t_sub']} | {G['t_sub']} | {G8['t_sub']} |")
    a(f"| 其中：置信度低于 0.65 | {V['conf']} | {G['conf']} | {G8['conf']} |")
    a(f"| 沿用旧示范的查询 | {pct(V['reuse_frac'])} | {pct(G['reuse_frac'])} | {pct(G8['reuse_frac'])} |")
    a(f"| 沿用时距上次检索的查询数：中位数 / 最多 | {V['age_median']:.0f} / {V['age_max']} | "
      f"{G['age_median']:.0f} / {G['age_max']} | {G8['age_median']:.0f} / {G8['age_max']} |")
    a(f"| 示范来自同一任务 | {pct(V['same_task'])} | {pct(G['same_task'])} | {pct(G8['same_task'])} |")
    a(f"| 示范和当前指针是同一子任务 | {pct(V['same_key'])} | {pct(G['same_key'])} | {pct(G8['same_key'])} |")
    a("")
    a("检索到的示范几乎都来自同一任务、同一子任务。问题不在“找错了任务”，在于找到的段处在什么阶段。")
    a("")
    a("### 4.2 示范落后了多少")
    a("")
    a("“落后”的定义：当前步数减去示范在它自己回合里的起始帧。训练时用查询帧代替当前步数。"
      "相差不到 25 帧时，示范的 25 步和机器人接下来要走的 25 步在时间上有重叠；落后 50 帧以上时，中间至少隔了一整段。")
    a("")
    a("| | 示范数 | 落后的中位数 | 10% / 90% 分位 | 相差不到 25 帧 | 落后 ≥ 50 帧 |")
    a("|---|---|---|---|---|---|")
    a(_lagrow("训练（每帧检索）", tr["lag"]))
    a(_lagrow("R3 + VLM：检索的那一刻", V["lag_now"]))
    a(_lagrow("R3 + VLM：沿用的查询", V["lag_reused"]))
    a(_lagrow("**R3 + VLM：全部查询**", V["lag_all"]))
    a(_lagrow("R3 + 真值：检索的那一刻", G["lag_now"]))
    a(_lagrow("**R3 + 真值：全部查询**", G["lag_all"]))
    a(_lagrow("R3 + 真值，每次 8 步：全部查询", G8["lag_all"]))
    a("")
    a(f"![落后的分布]({fig['fig_lag']})")
    a("")
    a("*图 6：左边是检索的那一刻，落后的中位数和训练一样是 0；中间是全部查询，测试时大多落后；右边是示范沿用了多少次查询。*")
    a("")
    a("检索的那一刻基本对齐（落后的中位数是 0，和训练一样），大幅落后来自沿用：每段微示范只有 25 帧，"
      "机器人每次查询走 25 步，沿用 k 次就落后约 25k 帧。"
      "这和失败回合里机器人可能停在原地无关，前几次查询就已经能看出来：")
    a("")
    a("| 查询 | 训练里同一帧的查询 | R3 + VLM | R3 + 真值 |")
    a("|---|---|---|---|")
    for qi, ff in ((1, 25), (2, 50), (3, 75)):
        te, ve, ge = tr["early"][ff], V["early"][qi], G["early"][qi]
        a(f"| 第 {qi} 次（第 {ff} 步） | 落后 {te['median']:+.0f}，{pct(te['overlap'])} 相差不到 25 帧 | "
          f"{ve['now']}/40 次检索；落后 {ve['median']:+.0f}，{pct(ve['overlap'])} | "
          f"{ge['now']}/40 次检索；落后 {ge['median']:+.0f}，{pct(ge['overlap'])} |")
    a("")
    a("表里“落后”是中位数，百分比是相差不到 25 帧的示范占比。真值规划器到第 50 步还没有一次换段，所以第 2 次查询全部沿用"
      "第 0 步的示范。VLM 规划器在第 50 步有不少次换段，所以第 2 次查询反而对齐得多，但这些换段大多太早（第 4.5 节）。")
    a("")
    a(f"![示范起始帧和当前步数]({fig['fig_staircase']})")
    a("")
    a("*图 7：每次查询用到的 3 段示范从它们回合里的哪一帧开始。训练时大多数示范在绿色带里；测试时检索一次以后，"
      "示范的起始帧不再变，点沿水平线往右走，越走离对齐线越远。黑线是第 4.3 节的例子。*")
    a("")
    a("### 4.3 例子 1：示范一直沿用")
    a("")
    a(f"![一次试验的逐次查询]({fig['fig_film']})")
    a("")
    a(f"*图 8：挑选规则：{ex_task}初始状态 40，也就是有视频的那次试验（每个任务只存了第 0 次试验的视频）。"
      "R1、R3 + VLM 规划器、R3 + 真值规划器三行是机器人顶部相机在每次查询时的画面；“它这次用的示范 1”两行是"
      "那次查询用的示范 1 的起始帧。*")
    a("")
    a(f"- **R1** 在第 {f1['first_close']} 步合夹爪，第 {f1['steps']} 步完成任务。")
    sv = fv["first_tsub_change"]
    a(f"- **R3 + VLM 规划器**：第 0 步检索到从第 {D.demos()[qv[0]['ids'][0]]['start']} 帧开始的示范。"
      f"第 {sv} 步规划器判断第一个子任务完成了，换段并重新检索，拿到从第 {D.demos()[qv[sv]['ids'][0]]['start']} 帧开始的示范。"
      f"之后一直沿用到第 {v_last} 步，到最后落后 {qv[v_last]['lag'][0]} 帧。它在第 {fv['first_close']} 步合夹爪，最后失败。")
    a(f"- **R3 + 真值规划器**：第 0 步检索到的示范一直用到第 {gt_reuse_steps} 步（沿用 {qg[gt_reuse_steps]['age']} 次，"
      f"落后 {qg[gt_reuse_steps]['lag'][0]} 帧）。它在第 {fg['first_close']} 步第一次合夹爪，合的时候离得最近的是 "
      f"`{fg['nearest_at_close']}`，不是要抓的碗。第 {fg['first_tsub_change']} 步仿真器判断要搬的碗被抓住了，"
      "换段后重新检索，之后又沿用到最后，最后失败。")
    a("")
    a("### 4.4 例子 2：换段那一步就合夹爪")
    a("")
    a(f"![换段的例子]({fig['fig_switch']})")
    a("")
    a("*图 9：挑选规则：按 TS1、TS2、TO1、TO2、goal 8、goal 9、libero_10 4、libero_10 6 的顺序，"
      f"找第一个满足条件的任务：R3 + VLM 规划器初始状态 40 那次试验里，第一次合夹爪正好发生在第一次换段那一步。结果是 {sw_task}。*")
    a("")
    a(f"- 第 {sw_t['first_tsub_change']} 步之前，示范都是从第 0 帧开始的接近段，25 步里夹爪一直开着。")
    a(f"- 第 {sw_t['first_tsub_change']} 步，规划器回答“完成了”，T_sub 换成 “{swq['t_sub']}”，重新检索。"
      f"新的示范 1 从第 {swd[0]['start']} 帧开始，是夹爪合着的搬运段。示范 2、3 从第 {swd[1]['start']} 帧开始，"
      f"分别在第 {swd[1]['close_at']}、{swd[2]['close_at']} 步合夹爪。")
    a(f"- 机器人在第 {sw_t['first_close']} 步，也就是换段后的第一个动作，就合上了夹爪。"
      f"这次试验里{'没有物体被抬起 5 cm 以上' if not sw_t['lifted'] else '抬起过 ' + '、'.join(sw_t['lifted'])}，最后失败。")
    a("")
    a("### 4.5 换段和合夹爪的统计")
    a("")
    a(f"![换段和合夹爪]({fig['fig_close']})")
    a("")
    a("*图 10：左边是 R3 + VLM 规划器每次试验里，第一次合夹爪的步数减去第一次换段的步数；右边是三种运行第一次合夹爪的时间。*")
    a("")
    a(f"- VLM 规划器：40 次试验里 {CV['n_switch']} 次换过段，第一次换段在{vlm_switch_steps}。")
    a(f"- 这 {CV['n_switch']} 次里：换段那一步第一次合夹爪 {CV['eq']} 次；换段之后才第一次合 {CV['after']} 次；"
      f"换段之前已经合过 {CV['before']} 次。前两类加起来 {CV['premature']} 次，换段时夹爪还没合过，“抓”不可能已经完成。")
    a(f"- 每次试验第一次换段时拿到的 {SV['n']} 段示范里，{SV['closed_phase']} 段是夹爪合着的段，"
      f"{pct(SV['closed_first'])} 第 1 步就是合着的夹爪，{pct(SV['has_close'])} 的 25 步里有合夹爪。"
      f"作为对照，第一次查询拿到的示范 {pct(SV['first_open'])} 一直是开着的夹爪。")
    a(f"- 结果，R3 + VLM 规划器第一次合夹爪集中在第 50 步（{CV['at50']} 次），也就是最常见的换段时刻。"
      f"第一次合夹爪的中位数：R1 第 {C1['fc_median']:.0f} 步，R3 + VLM 第 {CV['fc_median']:.0f} 步，"
      f"R3 + 真值第 {CG['fc_median']:.0f} 步。")
    a(f"- 真值规划器：40 次里 {CG['n_switch']} 次换过段（第一次在{gt_switch_steps}），"
      f"{40 - CG['n_switch']} 次一直没抓住、一直没换段。换段都发生在真正抓住之后，所以换段后拿到夹爪合着的示范是对的。")
    a(f"- 有物体被抬起 5 cm 以上的试验：R1 {C1['lifted']}/40，R3 + VLM {CV['lifted']}/40，R3 + 真值 {CG['lifted']}/40，"
      f"R3 + 真值、每次 8 步 {CG8['lifted']}/40。")
    a("")
    a("### 4.6 置信度")
    a("")
    a(f"![置信度]({fig['fig_conf']})")
    a("")
    a("*图 11：每次查询的置信度。*")
    a("")
    a(f"- R3 + VLM：最低 {V['conf_min']:.3f}，中位数 {V['conf_median']:.3f}，低于 0.65 的 {pct(V['conf_lt065'])}。"
      f"R3 + 真值：最低 {G['conf_min']:.3f}，中位数 {G['conf_median']:.3f}。")
    a(f"- 示范过时的时候置信度也不降。R3 + VLM：3 段都和当前相差不到 25 帧的查询（{V['n_aligned']} 次）中位数 {V['conf_aligned']:.3f}；"
      f"3 段都落后 100 帧以上的（{V['n_stale']} 次）{V['conf_stale']:.3f}；用置信度区分这两类的 AUC 是 {V['conf_auc']:.3f}"
      f"（p = {V['conf_auc_p']:.2f}）。R3 + 真值：{G['conf_aligned']:.3f} 对 {G['conf_stale']:.3f}"
      f"（AUC {G['conf_auc']:.3f}，p = {G['conf_auc_p']:.2f}）。AUC 接近 0.5，说明置信度分不开这两类。")
    a(f"- 任务书第 4.3 节的规则：如果低于 0.65 的查询不在 10%–90% 之间，就改用 val 置信度的中位数，也就是 {thr:.3f}。"
      f"按这个阈值，R3 + VLM 有 {pct(V['conf_lt_rule'])} 的查询会触发重新检索。但上面的结果说明，触发和示范是否过时基本无关。")
    a("")
    a("## 5. 怎么理解")
    a("")
    a("- 训练时，每个样本的示范都是对这一帧检索的：同一子任务、同一阶段，夹爪的时机也接近（图 2）。"
      "模型很可能学会了照着示范的阶段走，尤其是照着示范合夹爪。")
    a("- 测试时，两件事让示范和当前阶段对不上：")
    a("  1. 示范沿用。每次查询走 25 步，示范不变，越用越落后（第 4.2、4.3 节）。")
    a("  2. VLM 规划器换段太早。换来的是夹爪合着的示范，模型马上合夹爪，而这时物体还没被抓住（第 4.4、4.5 节）。")
    a("- 真值规划器去掉了第 2 件事，但第 1 件更严重，结果同样 3/40。每次只执行 8 步时，示范沿用得更久，0/40。")
    a(f"- R1 不看示范，没有这两件事，{sc['r1'][0]}/40。")
    a("")
    a("## 6. 局限")
    a("")
    a("- 落后是按步数算的，假设机器人和示范走得一样快。失败的回合里机器人可能停在原地，后半段的落后会算多。"
      "第 4.2 节的前几次查询不受这个影响。")
    a("- 每种设置只有 40 次试验。视频只有每个任务的第 0 次试验，图 8、图 9 只能用这几次。")
    a("- 示范“对不上”会不会让策略出错，本报告只给了相关的证据，没有做因果实验。第 7 节的检查可以直接回答。")
    a("- 训练检索的统计只看了起始帧和子任务，没有看示范的动作数值和目标差多少。M3 的离线拟合给过一个数"
      f"（{S['fit']['n']} 个训练样本，xyz 和转角的平均绝对误差）：R3 是 {S['fit']['policy']:.1f} 个刻度，"
      f"照抄示范 1 是 {S['fit']['copy']:.1f}。")
    a("")
    a("## 7. 建议的检查（都不用训练）")
    a("")
    a("下面都在 R3 第 4000 步的检查点上跑，用同样 8 个任务 × 初始状态 40–44。")
    a("")
    a("| 编号 | 规划器 | 检索 | 要回答的问题 |")
    a("|---|---|---|---|")
    a("| A | 真值 | 每次查询都检索（阈值 1.01） | 示范和训练时一样对齐的时候，R3 能到多少 |")
    a("| B | VLM | 每次查询都检索（阈值 1.01） | 加上 VLM 规划器的换段错误后掉多少 |")
    a(f"| C | VLM | 任务书规则的阈值 {thr:.3f} | M4 原定的设置下是多少 |")
    a("")
    a("- 阈值设成 1.01 时，置信度总是低于阈值，所以第一次以外的每次查询都会重新检索，不用改代码。每次检索要多编码一次查询，"
      "单次查询会慢一些。")
    a(f"- 怎么读结果（建议的标准）：A 到 15/40 左右或更高，和 R1 的 {sc['r1'][0]}/40 差不多，就说明 R3 失败主要是因为测试时示范对不上；"
      "A 仍在 5/40 以下，说明问题在模型本身（示范格式、训练量），和检索时机关系不大。B 和 A 的差就是规划器的影响。"
      "40 次试验分辨不了几次的差别，这些只是粗判。")
    a("- 每次 40 次试验，参考 R3 val 的用时约 20 分钟；和 R2 训练共用 GPU 会慢一些（估计）。")
    a("- 每次都检索和论文的做法不同，A、B 只能当诊断用。如果要改 M4 的检索方式，需要你决定，并在报告的差别表里写明。")
    a("")
    a("## 附录 A：数据来源")
    a("")
    a("| 内容 | 文件 |")
    a("|---|---|")
    a("| 示范库、帧、动作、状态 | `ici_vla/data/microdemos.json`、`data/index/`、`data/frames/`、`data/stats.json` |")
    a("| 子任务切分和名字 | `ici_vla/data/segments.json`、`data/subtask_names.json`、`data/splits.json` |")
    a("| 训练用的检索 | `ici_vla/data/retrieval/policy_top3.{npy,json}`、`policy_top3_sims.npy` |")
    a("| RD-Encoder 的挖掘和 Recall | `ici_vla/outputs/retriever/rounds.json`、`mined_round_1.json` |")
    for r in ("r1", "r3_vlm", "r3_gt", "r3_gt8"):
        a(f"| {D.RUNS[r][0]} | `{D.RUNS[r][1].replace('/high_perf_store3/users/fuhu/zero-wam/', '')}/` |")
    a("| 论文的 Recall、检索规则、阈值规则 | `ici_vla/GOAL.md` 第 1、4.1、4.3 节 |")
    a("")
    a("## 附录 B：重写部分的核对")
    a("")
    a("- 训练查询的顺序（`policy_queries`）：本报告重写后，sha256 和 `policy_top3.json` 里的 `queries_sha256` 相同。")
    a("- DTW 和末端轨迹：本报告重写后，前 50 个锚点正例的 DTW 和 `mined_round_1.json` 的 `pos_dtw` 完全相同。")
    a("- 0–1000 的映射：照 `iv/text.py` 的 `to_bins`（按训练数据的最小、最大值线性映射，取整，截断）。")
    a("- 视频第 k 帧就是第 k 步交给策略的顶部画面（`libero_icl/eval_libero.py` 在调用策略前记下这一帧），只存第 0 次试验。")
    a("")
    a("## 附录 C：生成方法")
    a("")
    a("```")
    a("cd reports/ici_retrieval_20261209 && mkdir -p tmp && CUDA_VISIBLE_DEVICES=\"\" PYTHONDONTWRITEBYTECODE=1 \\")
    a("  MPLCONFIGDIR=tmp TMPDIR=tmp PYTHONPATH=src $ZW/conda_envs/openpi/bin/python src/make.py && rm -rf tmp")
    a("```")
    a("")
    a("`make.py` 最后检查报告里每个带小数点的数都能在 `numbers.json` 里找到。")
    a("")
    return "\n".join(L)
