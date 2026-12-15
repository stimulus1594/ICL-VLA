# LIBERO 子任务划分数据：可视化

生成时间 2026-12-05 12:14 UTC。图和数字都由 `src/make.py` 从下面三类文件算出。只读这些文件，没有改动别的目录：

- 子任务标签：`embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json`，130 个文件，一个任务一个。
- 画面和末端轨迹：`shared/datasets/libero_original_hdf5/<suite>/<task>_demo.hdf5`（第三人称相机、手腕相机、末端位置、夹爪）。
- 任务编号：LIBERO 官方的 `libero_suite_task_map.py`。下文 "Spatial 3" 指 Spatial 套件官方顺序里的第 3 个任务（从 0 数）。

12-03 的报告 `reports/libero_subtask_labels_20261203/REPORT.md` 讲标签是怎么算出来的、对不对。这份只看数据本身：每个任务切成哪几段，每段多长，50 条示范之间差多少，边界那一刻的画面是什么。

## 0. 结论

- **规模。** 130 个任务、6,500 条示范，共 13,623 个子任务，106 个不同的子任务名。名字就是 BDDL 谓词，例如 `grasp akita_black_bowl_1`（抓黑碗）、`on akita_black_bowl_1 plate_1`（黑碗放到盘子上）。
- **结构。** 按任务数，1 段的 15 个，2 段的 96 个，3 段的 11 个，4 段的 8 个。Spatial 和 Object 的 20 个任务全是"抓 X → 放 X"两段。3、4 段的 19 个任务里，Goal 1 个，LIBERO-10 9 个，LIBERO-90 9 个。
- **一致性。** 122/130 个任务的 50 条示范子任务序列完全相同。其余 8 个任务共 61 条示范和本任务最常见的序列不同。除去平底锅任务打平的 25 条，剩下 36 条全在 12-03 报告的问题清单里。
- **时长。** 示范长度中位 7.1 s，LIBERO-10 最长，中位 13.2 s。一段的时长中位：抓取 3.1 s（含伸手），放置 3.0 s（含搬运），开关类 4.3 s。
- **示范之间差多少。** 同一任务里同一位置的一段，时长在示范之间的变异系数中位：抓取 0.20，放置 0.18，开关类 0.14。按时间比例对齐示范的话，同一个中间边界在示范里的相对位置，10%–90% 范围的宽度中位是 0.10 个示范长度（142 个中间边界）。要把不同示范的同一个动作节点对上，得按子任务边界对齐。
- **我们实验用的 4 个留出任务**（S1、S2、O1、O2）都是两段，50 条示范序列完全一致，示范长度中位分别是 5.0、5.7、7.0、7.0 s。各看 8 条示范，"抓 X"结束那一步的手腕画面里，物体都卡在两指之间（图 6）。
- **图里能看到的已知问题。** 12-03 报告列出的 102 条问题示范在甘特图里用 ◆ 标出，4 个标准套件 29 条，LIBERO-90 73 条。最显眼的是 Spatial 里伸得很长的橙色条：抓着碗的时候指垫接触断开超过 10 步，抓取段被拆成两段，"抓 X"的结束点晚了。Spatial 有 14 条这样的示范，全数据 33 条。

| 套件 | 任务 | 示范 | 1 / 2 / 3 / 4 段的任务数 | 50 条序列完全一致的任务 | 示范长度中位（5%–95%） |
| --- | --- | --- | --- | --- | --- |
| Spatial | 10 | 500 | 0 / 10 / 0 / 0 | 10/10 | 6.2 s（4.6–8.3） |
| Object | 10 | 500 | 0 / 10 / 0 / 0 | 10/10 | 7.4 s（6.2–8.9） |
| Goal | 10 | 500 | 3 / 6 / 1 / 0 | 9/10 | 5.5 s（4.3–10.2） |
| LIBERO-10 | 10 | 500 | 0 / 1 / 3 / 6 | 8/10 | 13.2 s（9.3–20.5） |
| LIBERO-90 | 90 | 4,500 | 12 / 69 / 7 / 2 | 85/90 | 7.0 s（4.5–11.8） |
| **合计** | **130** | **6,500** | **15 / 96 / 11 / 8** | **122/130** | **7.1 s（4.5–13.3）** |

## 1. 一条示范怎么读

![一条示范](figures/fig1_one_demo.jpg)

*图 1　LIBERO-10 0 · L2「put both the alphabet soup and the tomato sauce in the basket」demo_0（选取规则：LIBERO-10 官方顺序的第一个任务，demo_0）。上两行是开始和每个子任务结束那一步的画面，边框颜色是子任务类型。中间是子任务时间轴，虚线连到对应的画面。下面三行是两指间距（灰底是夹爪闭合指令）、末端高度和末端速度，竖虚线是子任务边界。*

- 每条示范切成首尾相接的几段，第 k 段是 `[start, end)`，单位是控制步，20 步 = 1 秒。最后一段结束以后、录制结束之前的几步不属于任何子任务，图里画成灰色。
- **"抓 X"在物体被夹住的那一步结束。** 判定是两个指垫都碰到物体，或者物体比开始时高 2 cm 以上并且在末端附近（12-03 报告 §2.2）。这一段从上一段结束算起，所以包含伸手、对准和没夹住的尝试。图 1 的第一段就是这样：这一段里夹爪合了 3 次，在第 49、89、125 步（2.45、4.45、6.25 s）。前 2 次两指间距最小到 0.2 cm、1.7 cm，比夹着字母汤时的 6.3 cm 小得多，说明两指之间没有东西。最后一次合上以后间距停在 6.3 cm，第 130 步（6.50 s）判定抓住，第一段结束。
- **"放 X 到 Y"在 On/In 谓词成立、并且一直保持到最后的那一步结束。** 图 1 第三列，字母汤已经在篮子里。
- **开关类**（开、关抽屉和微波炉门，开、关炉子）在 LIBERO 自己的谓词越过阈值的那一步结束，例如抽屉拉出超过 14 cm。
- 同一任务里第二个物体的两段画成浅色，方便看顺序。
- 画面和步的对应：标签的第 e 步是录制的第 e 个仿真状态。HDF5 里的 `obs[t]` 是执行第 t 个动作以后录的，所以第 e 步的画面取 `obs[e-1]`。核对过：`obs/joint_states[t]` 和 `states[t+1]` 里的关节角逐位相同。

## 2. 130 个任务各切成哪几段

![4 个标准套件](figures/fig2a_atlas_4suites.png)

*图 2a　Spatial、Object、Goal、LIBERO-10 的 40 个任务，一行一个。条是按最常见序列的示范算出的每段平均时长，灰色是目标完成以后。条下面的细线是每个边界在示范之间的 10%–90% 范围，颜色和结束的那一段相同。右边是"序列和最常见序列相同的示范数 · 示范长度中位"。红字是留出任务，蓝字是训练任务里的门槛任务（`pi0_check/GOAL.md` 第 78、85 行）。*

- **Spatial、Object：** 都是"抓 → 放"。Spatial 的抓取段平均 3.1 s、放置段 2.5 s；Object 是 3.1 s 和 3.8 s。Object 的放置段更长，搬得也更远：抓住和放好这两个时刻，末端的水平距离中位 43 cm，Spatial 是 26 cm。
- **Goal：** 3 个任务只有 1 段（open the middle drawer of the cabinet、push the plate to the front of the stove、turn on the stove）。Goal 3「open the top drawer and put the bowl inside」的 BDDL 目标只写了"碗在上层抽屉里"，标注器补了隐含步骤"打开上层抽屉"（紫色）。全数据只有这一个任务用了隐含步骤。
- **LIBERO-10：** 6 个 4 段（两个物体，各抓一次、放一次），3 个 3 段（一个开关类步骤加一次抓放），1 个 2 段（pick up the book and place it in the back compartment of the caddy）。
- **平底锅任务**（LIBERO-90 K9 · 90-42「put the frying pan under the cabinet shelf」）：50 条里 25 条有"抓平底锅"、25 条没有，打平。最常见序列沿用 12-03 报告的取法，算作 1 段。12-03 报告认为没有抓取的那 25 条是漏标：锅是拖着走的，两个指垫没有同时夹住，也没抬高 2 cm。

![LIBERO-90](figures/fig2b_atlas_libero90.png)

*图 2b　LIBERO-90 的 90 个任务，按厨房（K）、客厅（L）、书房（St）和场景号排，场景之间有细线分隔。读法同图 2a。*

## 3. 每条示范的划分

![Spatial 和 Object](figures/fig3a_gantt_spatial_object.png)

*图 3a　Spatial 和 Object：每个面板是一个任务的 50 条示范，一行一条，从上到下由短到长。红箭头：这条示范的子任务序列和多数不同。黑菱形：12-03 报告列出的问题示范，标题里 ◆ 后面是条数。*

![Goal 和 LIBERO-10](figures/fig3b_gantt_goal_10.png)

*图 3b　Goal 和 LIBERO-10，读法同图 3a。每个套件用自己的横轴范围。*

![LIBERO-90](figures/fig4_gantt_libero90.png)

*图 4　LIBERO-90 的 90 个任务，读法同图 3a，横轴统一。标题是红色的任务有示范和多数序列不同。*

- **Spatial 里伸得很长的橙色条**是"抓取段被拆开"：抓着碗的时候指垫接触断开超过 10 步，标注器取"放置前最后一段抓取"的开始做边界，"抓 X"就一直延伸到第二段抓取开始。全数据 33 条，CapPro 只在它的训练集里修了其中 13 条（12-03 报告 §4.2）。
- **顺序和多数不同**最多的任务：L4 · 90-64「stack the right bowl on the left bowl and place them in the tray」13 条，L4 · 90-63「stack the left bowl on the right bowl and place them in the tray」7 条，LIBERO-10 6 · L6「put the white mug on the plate and put the chocolate pudding to the right of the plate」6 条，K1 · 90-8「open the top drawer of the cabinet and put the bowl in it」6 条。多数是因为先完成的那个谓词后来断开过（碗没放稳，或者抽屉退回到 14 cm 以内），完成时刻要等它重新稳定，于是排到了后面的步骤之后（12-03 报告 §3.2）。
- **红箭头和 ◆：** 除平底锅任务外，序列和多数不同的 36 条示范里 36 条在 12-03 的清单里。平底锅任务打平，没有画红箭头，◆ 标的是没有"抓平底锅"的那 25 条。
- ◆ 的 5 类：顺序和多数不同 34，抓取段被拆开 33，误判抓取 9，漏了抓取 26（平底锅 25，其余在 L3 · 90-58「pick up the ketchup and put it in the tray」1 条），漏了隐含步骤 1。合计 103 个，有 1 条示范同时属于两类，所以是 102 条示范。

## 4. 边界那一刻的画面

每个任务取 demo_0（固定规则），画开始和每个子任务结束那一步的第三人称画面，边框颜色是子任务类型。demo_0 如果在 12-03 的问题清单里，标题上方用红字写出问题。

![Spatial 和 Object 的关键帧](figures/fig5a_keyframes_spatial_object.jpg)

*图 5a　Spatial（左）和 Object（右）。*

![Goal 和 LIBERO-10 的关键帧](figures/fig5b_keyframes_goal_10.jpg)

*图 5b　Goal（左）和 LIBERO-10（右）。Goal 9「put the wine bottle on the rack」的 demo_0 是 12-03 报告查出的误判抓取："抓酒瓶"结束时夹爪没有拿着瓶子。*

![LIBERO-90 关键帧 1](figures/fig5c_keyframes_libero90_1.jpg)

*图 5c　LIBERO-90 第 1–30 个（顺序同图 2b）。*

![LIBERO-90 关键帧 2](figures/fig5d_keyframes_libero90_2.jpg)

*图 5d　LIBERO-90 第 31–60 个。*

![LIBERO-90 关键帧 3](figures/fig5e_keyframes_libero90_3.jpg)

*图 5e　LIBERO-90 第 61–90 个。*

- 我逐张看了这 5 张图。画面是 128×128 的原始分辨率，只看得出大的错误，例如抓取边界时夹爪离物体很远，或者放置边界时物体还没到目标附近。这样的错误没有看到。
- 只看边界那一帧，看不出边界来得太晚。例如图 5c 的 K4 · 90-27「put the wine bottle on the wine rack」demo_0，画面里"抓酒瓶"结束时夹爪确实在瓶子上，但这已经是 13.65 s。标签里的第一段抓取是 7.30–12.10 s：这段时间两个指垫一直碰着瓶子（第 146–233 步），两指间距中位 1.6 cm，到 11.60 s 松开夹爪时，末端已经带着瓶子水平移动了 40 cm、升高了 20 cm；"酒瓶在酒架上"在 11.05 s 就第一次成立了。按"物体刚被抓住的那一步"，"抓酒瓶"应该在 7.30 s 结束。12-03 报告之后做的抓取规则复查（`reports/libero_subtask_labels_20261203/cache/grasp_rule_cases.json`，上面的指垫接触也取自这里）把它归为 `false grasp after release`：松手以后，"抬高 + 离末端近"的备用规则又判成抓住。那份报告的问题清单还没有按复查更新，所以这里的 ◆ 没有标它。

## 5. 留出任务：同一个边界在 8 条示范里

![留出任务的边界](figures/fig6_heldout_boundaries.jpg)

*图 6　S1、S2、O1、O2 的 demo_0–demo_7（固定规则）。每个任务三行："抓 X"结束时的第三人称画面和手腕画面，"放 X"结束时的第三人称画面。*

- 32 张"抓 X"结束的手腕画面里，物体都卡在画面底部的两指之间：黑碗是碗沿卡在两指间，牛奶盒和番茄酱罐在两指正中。32 张"放 X"结束的第三人称画面里，夹爪都在盘子或篮子正上方；按标签，这一步物体已经在盘子上或篮子里，画面里被夹爪挡住了一部分。不同示范里的同一个子任务边界，对应的是同一个动作节点。
- 边界的时刻在示范之间不同，范围见下表。

| 角色 | 任务 | 子任务 | 一致 | 每段平均时长 | 边界时刻的 10%–90% 范围 | 示范长度中位 |
| --- | --- | --- | --- | --- | --- | --- |
| 留出 S1 | Spatial 3：pick up the black bowl on the cookie box and place it on the plate | 抓黑碗 → 黑碗放到盘子上 | 50/50 | 2.8 s / 1.7 s | 2.5–3.0 s；4.0–5.0 s | 5.0 s |
| 留出 S2 | Spatial 8：pick up the black bowl next to the plate and place it on the plate | 抓黑碗 → 黑碗放到盘子上 | 50/50 | 3.5 s / 1.9 s | 2.9–4.1 s；4.6–6.6 s | 5.7 s |
| 留出 O1 | Object 7：pick up the milk and place it in the basket | 抓牛奶 → 牛奶放进篮子 | 50/50 | 2.8 s / 4.0 s | 2.4–3.1 s；6.0–7.9 s | 7.0 s |
| 留出 O2 | Object 5：pick up the tomato sauce and place it in the basket | 抓番茄酱罐 → 番茄酱罐放进篮子 | 50/50 | 3.5 s / 3.3 s | 2.8–4.8 s；6.0–8.3 s | 7.0 s |
| 门槛 TS1 | Spatial 6：pick up the black bowl next to the cookie box and place it on the plate | 抓黑碗 → 黑碗放到盘子上 | 50/50 | 3.4 s / 2.3 s | 2.9–4.3 s；5.0–6.5 s | 6.2 s |
| 门槛 TS2 | Spatial 4：pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 抓黑碗 → 黑碗放到盘子上 | 50/50 | 3.3 s / 3.6 s | 2.8–3.7 s；6.1–7.8 s | 7.4 s |
| 门槛 TO1 | Object 9：pick up the orange juice and place it in the basket | 抓橙汁 → 橙汁放进篮子 | 50/50 | 2.8 s / 3.6 s | 2.4–3.0 s；5.5–7.7 s | 6.7 s |
| 门槛 TO2 | Object 4：pick up the ketchup and place it in the basket | 抓番茄酱瓶 → 番茄酱瓶放进篮子 | 50/50 | 3.6 s / 3.9 s | 2.8–4.4 s；6.5–9.5 s | 7.6 s |

## 6. 末端轨迹

![末端轨迹](figures/fig7_paths.png)

*图 7　四个任务的全部 50 条示范（选取规则：S1、O1、图 1 的任务、LIBERO-10 官方顺序里第一个有开关类步骤的任务）。左：末端的俯视轨迹（世界坐标），按子任务着色，灰点是开始，黑点是子任务结束。右：末端高度随时间变化。*

- 抓取边界的黑点在俯视图里聚成一小团（物体的位置），在高度图里落在末端高度的低谷；放置边界的黑点聚在目标上方。
- 边界处末端的水平位置，离 50 条示范中心点的距离（中位数）：
  - Spatial 3（留出 S1）：抓黑碗 1.6 cm；黑碗放到盘子上 1.5 cm
  - Object 7（留出 O1）：抓牛奶 1.0 cm；牛奶放进篮子 2.9 cm
  - LIBERO-10 0 · L2：抓字母汤 1.7 cm；字母汤放进篮子 2.9 cm；抓番茄酱罐 1.8 cm；番茄酱罐放进篮子 3.7 cm
  - LIBERO-10 2 · K3：打开炉子 1.7 cm；抓摩卡壶 2.1 cm；摩卡壶放到炉面上 2.2 cm
- 以 S1 为例，"抓黑碗"和"黑碗放到盘子上"结束时刻的 10%–90% 范围分别宽 0.4 s 和 1.0 s，结束时末端位置离中心点中位 1.6 cm 和 1.5 cm。

## 7. 统计

![统计](figures/fig8_stats.png)

*图 8　(a) 每个套件里任务的段数。(b) 示范长度。(c) 各类子任务的时长，全部 13,623 段。(d) 同一任务、同一位置的一段，时长在示范之间的变异系数（只用序列和最常见序列相同、并且这样的示范不少于 10 条的任务），以及整条示范长度的变异系数。*

- 示范长度中位：Spatial 6.2 s，Object 7.4 s，Goal 5.5 s，LIBERO-10 13.2 s，LIBERO-90 7.0 s。
- 一段的时长（5%–95%）：抓取 2.2–6.2 s，放置 1.6–5.0 s，开关类 2.6–8.8 s。
- 整条示范长度的变异系数中位 0.11，比单独一段（0.18–0.20）小。
- 按示范数，1 段的 726 条，2 段的 4,825 条，3 段的 549 条，4 段的 400 条。

![子任务名](figures/fig9_names.png)

*图 9　(a) 按谓词，不同的子任务名有多少个。(b) 被最多任务的最常见序列共用的 20 个名字，按套件分色。名字是 BDDL 实例名：同名在不同场景里是同一类物体、同一个角色，位置不一定相同。*

- 106 个名字里，49 个出现在至少 2 个任务里。最常见的是「抓黑碗」（30 个任务）、「黑碗放到盘子上」（14 个）、「抓黑书」（12 个）。
- 4 个留出任务的第一段在别的任务里也有同名的段：「抓黑碗」（S1、S2）出现在 30 个任务里，「抓牛奶」（O1）2 个，「抓番茄酱罐」（O2）5 个，都含留出任务自己。

## 8. 和 12-03 报告的关系

- 12-03 报告讲做法（逐步读仿真状态，按谓词和抓取切段）、检查（重跑、对照夹爪、对照人手示范）和已知问题（5 类，102 条示范）。这份没有重新检查，只把那份清单里的示范标了出来。
- 那份报告留下的两件事这里没有处理：问题清单按之后的复查更新（第 4 节的例子），以及抓取规则要不要改。

## 9. 文件和复现

| 文件 | 内容 |
| --- | --- |
| `REPORT.md` | 本报告，图在 `figures/` |
| `REPORT_inline.md` | 同一份报告，图片以 base64 内嵌，单个文件就能看 |
| `numbers.json` | 报告里的数字、选取规则，以及每个任务的序列、平均时长和边界范围 |
| `per_task.csv` | 130 个任务一行一个：段数、一致性、中文和 BDDL 的子任务序列、每段平均时长 |
| `src/` | `data.py` 读标签和 HDF5，`figs_data.py`、`figs_frames.py` 画图，`report_text.py` 写报告，`make.py` 是入口 |

```bash
cd /high_perf_store3/users/fuhu/zero-wam/reports/libero_subtasks_viz_20261205
mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
    /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp
```

只用 CPU，只写本目录。
