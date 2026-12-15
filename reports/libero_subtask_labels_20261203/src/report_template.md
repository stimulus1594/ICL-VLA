# LIBERO 机器人示范的子任务标签：做法、结果和检查

生成时间 {{NOW}} UTC。

- 标签：`embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json`（130 个文件）和汇总 `embodied_icl/outputs/subtasks/libero_raw_summary.json`。
- 标注代码：`embodied_icl/eicl/libero_subtasks.py`。
- 本报告的图和数字都由 `src/` 下的脚本重新算出，来源见第 8 节和 `numbers.json`。报告只读这些文件，没有改动标签和别的项目。

![一页看懂](figures/fig00_key_numbers.png)

## 0. 结论

- **标签是什么。** 每条 LIBERO 原始示范被切成 1–4 个首尾相接的子任务。每段有名字和起止步，例如 `grasp akita_black_bowl_1`、`on akita_black_bowl_1 plate_1`。名字就是 BDDL 谓词，所以同一任务的不同示范、机器人示范和人手示范可以按名字对齐。
- **怎么来的。** 不重放动作，而是把录下来的仿真状态一步一步设回 MuJoCo。每一步计算 BDDL 目标谓词和"物体是否被抓住"。某个谓词从某一步起一直为真到结束，那一步就是一个子任务的结束点。On/In 目标在放置前那次抓取开始的地方再切一刀，分成"抓"和"放"两段。
- **覆盖。** {{TASKS}} 个任务、{{DEMOS}} 条示范全部有标签。全部示范都在某一步达成目标，{{SUCC_LAST}} 条（{{SUCC_LAST_PCT}}）最后一步仍满足。按任务数，1 个子任务的 {{M1}} 个，2 个的 {{M2}} 个，3 个的 {{M3}} 个，4 个的 {{M4}} 个。
- **一致性。** {{SHARE1}}/{{TASKS}} 个任务里，50 条示范的子任务序列完全相同。
- **检查。**
  - 在 CPU 上重跑了 {{RR_N}} 条示范，事件、子任务、抓取段和谓词时刻和存档逐项相同（{{RR_SAME}}/{{RR_N}}）。
  - {{G_N}} 个"抓 X"边界和夹爪对照：比手指停止合拢的时刻中位只晚 {{G_STOP_MED}} 步，在 {{G_COMPARABLE}} 个可比的边界里 {{G_STOP_SHARE}} 的差距小于示范长度的 5%。比闭合指令系统性地晚 {{G_CLOSE_MED}} 步，这是手指合拢所需的时间，因为标签的"抓住"要求两个指垫都碰到物体。
  - LIBERO-Ego 的 {{EGO_N}} 条人手示范里，{{EGO_M}} 条（{{EGO_PCT}}）独立检测到的捏合次数和机器人标签的子任务序列对得上。
- **已知问题。** {{ISSUES}} 条示范（{{ISSUES_PCT}}）的标签和实际不一致（有 {{ISSUES_OVERLAP}} 条同时属于两类），分五类：
  - {{V_ORDER}} 条子任务顺序和多数不同。其中 {{V_ORDER_LOSS}} 条是因为谓词达成后中途断开，"稳定时刻"变晚。
  - {{SPLIT}} 条"抓 X"的结束点晚了 {{SPLIT_MIN}}–{{SPLIT_MAX}} 步：抓着物体时指垫接触断开超过 10 步，抓取段被拆成两段。CapPro 只在它的训练集里修了其中 {{SPLIT_CAP}} 条。
  - {{FG_N}} 条"抓 X"的结束点是误判：物体已经放到比开始高的地方、松了手，夹爪还在附近，"抬高 + 离末端近"这条备用规则又判成"抓住"。其中 {{FG_OPEN}} 条判定时夹爪是张开的。
  - {{MISSED}} 条漏了"抓 X"：平底锅任务 {{PAN_MISSED}} 条，番茄酱任务 {{KETCHUP}} 条。物体被拖着走，没被两个指垫同时夹住，也没抬高 2 cm。
  - {{V_IMPL}} 条漏了隐含步骤"打开抽屉"。
- **对下游的影响。** critic 直接用存档标签算真值进度，这些示范的进度有偏差。CapPro 用到的 {{CAP_EPISODES}} 条示范里有 {{CAP_SPLIT}} 条抓取段拆开，已在它的阶段文件里修正；另有 {{CAP_ORDER}} 条顺序不同、{{CAP_IMPL}} 条漏隐含步骤，没有改边界，按子任务名配描述（它的 `not_in_canonical_order` 列表正好是这 {{CAP_ORDER_IMPL}} 条）；误判抓取的有 {{CAP_FG}} 条。这些示范占比很小，但做逐任务分析时要知道它们在哪：逐条清单在 `numbers.json` 的 `issues.lists`。

## 1. 标签长什么样

下面是 libero_goal「open the top drawer and put the bowl inside」的任务字段和 `demo_0` 的标签，直接从标签文件里取出：

```json
{{JSON_EXAMPLE}}
```

**每条示范的字段**

| 字段 | 含义 |
| --- | --- |
| `T` | 示范的步数（原始 HDF5，20 Hz） |
| `success` / `success_any` | 最后一步满足全部目标 / 某一步满足全部目标 |
| `pred_first_true` / `pred_done` | 每个目标谓词第一次为真的步 / 完成时刻（从这一步起一直为真到结束） |
| `grasps` | 每个被移动物体的抓取段 `[开始, 结束)`，已合并、去掉短段 |
| `events` | 所有事件 `[结束步, 名字, 来源]`，按时间排序 |
| `subtasks` | 子任务 `{name, start, end, source}`，第 k 段是 `[start, end)`，首尾相接 |

**每个任务的字段**：`goal_predicates`（BDDL 目标）、`moved_objects`（被 On/In 移动的物体）、`tracked_implicit`（跟踪的抽屉、门、开关）、`canonical_implicit`（采用的隐含步骤）、`xml_reset`（是否用示范自己的模型重置）、`language`、`bddl`。

- `source` 有三种：`goal`（目标谓词）、`grasp`（抓取）、`implicit`（隐含步骤）。
- 最后一段结束以后的步不属于任何子任务，进度记为 1。这一截中位 {{TAIL}} 步。

## 2. 做法

![流程](figures/fig01_pipeline.png)

*图 1　标注流程，从左到右：输入、逐步读仿真、切段规则、输出。*

### 2.1 为什么读状态，不重放动作

- 原始 HDF5 的 `states` 是每一步完整的 MuJoCo 状态。标注器把它们依次设回仿真器（`set_state_from_flattened` 再 `forward`），得到的就是录制时那一步的场景。动作重放会漂移，读状态没有这个问题。
- 柜子、架子这类固定家具没有自由关节，位姿不在状态向量里，只在录制时的模型 XML 里。所以每条示范先用它自己的 `model_file` 重置环境，资源路径改到本地（`remap_model_xml`）。不这样做，和家具有关的谓词会按 `env.reset()` 随机摆出来的家具位置去算。
- {{XML_FALSE}} 个任务用录制的 XML 重置时报错，回退到 BDDL 模型加固定种子 0，记为 `xml_reset = false`：{{XML_FALSE_LIST}}。代码注释举的报错原因是物体改了名（例如 `salad_dressing_1` 改成 `new_salad_dressing_1`）。这 4 个任务的 200 条示范仍然全部在某一步达成目标。
- 整个数据集 {{STATES}} 个状态，{{RUN_WORKERS}} 个进程 {{RUN_SECONDS}} 秒跑完（`embodied_icl/logs/libero_subtasks_full.log`）。

### 2.2 每一步读的三类信号

| 信号 | 对谁 | 判定 |
| --- | --- | --- |
| 目标谓词 | BDDL 目标里的每个谓词：In、On、Open、Close、TurnOn、TurnOff | LIBERO 自己的 `_eval_predicate`。例如抽屉 Open = 滑轨拉出超过 14 cm；微波炉门 Open = 转过 1.3 rad；炉子 TurnOn = 旋钮转过 0.5 rad（`libero/envs/objects/articulated_objects.py`） |
| 抓取标志 | 每个被 On/In 移动的物体 | 两个指垫都接触物体（robosuite `_check_grasp`）。或者物体比开始时高 2 cm 以上，并且满足三条之一：物体原点离末端 < 12 cm；两指宽度 < 7 cm 且离末端 < 25 cm；物体碰到夹爪的任一部件 |
| 隐含状态 | 目标没有涉及的每个抽屉、门（Open）和开关（TurnOn） | 同样用 LIBERO 的谓词 |

抓取标志里"抬高"这条备用规则的理由写在代码注释里：抓锅柄时可能只有一个指垫接触，而且锅的原点离夹爪很远；有些物体（LIBERO-90 的黄油）从不报告指垫接触。

### 2.3 从信号到子任务的规则

1. **完成时刻。** 目标谓词从某一步起一直为真到示范结束，这一步就是它的完成时刻。谓词先成立、断开、再成立的情况很常见：{{LATE_DEMOS}} 条示范（{{LATE_PCT}}）里至少有一个目标谓词这样，完成时刻比第一次成立中位晚 {{LATE_GAP}} 步，例如物体刚放下的几步里谓词时断时续（图 11 f）。规则取最后稳定的那一步，所以这类抖动不会多切出子任务。
2. **抓取段。** 抓取标志为真的连续区间。间隔不超过 10 步的两段合并，短于 3 步的丢掉。
3. **On/In(X, Y) 拆成两段。** "grasp X" 结束于完成时刻之前最后一段抓取的开始，也就是物体刚被抓住的那一步。"on/in X Y" 结束于谓词的完成时刻。
4. **其他目标谓词**（Open、Close、TurnOn、TurnOff）各算一个子任务，结束于完成时刻。
5. **开始时就为真的谓词不算子任务。** 全数据只有 KITCHEN_SCENE8 的两个任务里的 TurnOn(炉子)：这两个场景里炉子一开始就开着。
6. **达成后又失去。** 某个谓词最后一步不成立，但示范中某一步全部目标都成立，就取这个谓词包含那一步的为真区间的开头。{{LOST}} 条示范这样处理。
7. **隐含步骤。** BDDL 目标不总是列出每一步。例如「open the top drawer and put the bowl inside」的目标只有 In(碗, 上层抽屉)。所以标注器跟踪场景里每个抽屉、门和开关。取值在首末两步不同，并且在最后一个目标完成之前就稳定下来，就记一个事件。同一任务至少 60% 的成功示范都有这个事件，才采用。全数据只有 `{{IMPL_TASK}}` 采用了隐含步骤，{{IMPL_N}}/50 条示范有。
8. **排序。** 所有事件按结束步排序，首尾相接成子任务：第 k 段是 `[end_{k-1}, end_k)`。
9. **进度标签**（下游用）：p_t = (k + (t − start_k) / (end_k − start_k)) / M，其中 k 是 t 所在的段号，M 是段数；最后一段结束以后为 1。

### 2.4 一条示范走一遍

![一条示范怎么切](figures/fig02_worked_example.png)

*图 2　libero_goal「open the top drawer and put the bowl inside」demo_0。上排是三个边界和闭合指令时刻的画面。中间是逐步信号：抽屉拉出距离、两指宽度和闭合指令、碗的高度和到末端的距离，以及规则用到的布尔信号。底部是得到的子任务。*

- 抽屉第 56 步拉出超过 14 cm，之后一直保持，这是隐含步骤"打开上层抽屉"的结束点。
- 第 100 步动作里发出闭合指令，两指在之后十几步里合拢到碗沿。第 115 步两个指垫都碰到碗，抓取段从这里开始，"抓黑碗"在这里结束。
- 第 159 步碗进到抽屉里，In 成立并一直保持到结束，"黑碗放进上层抽屉"在这里结束。之后 11 步是"完成后"。

![另外两个例子](figures/fig03_more_examples.png)

*图 3　A：开关类目标自己就是一个子任务，结束于旋钮转过阈值的那一步。B：两个物体的任务，每个 On 目标各拆成"抓"和"放"，按结束时刻排成四段。*

## 3. 结果

### 3.1 覆盖和成功

{{TABLE_SUITES}}

![数据集概况](figures/fig04_dataset.png)

*图 4　(a) 按最常见的子任务序列，每个任务切成几段。(b) 示范在最后一步是否仍满足目标（横轴从 95% 开始）。(c) {{SUBTASKS}} 个子任务按类型：抓取 {{F_GRASP}}，放置 {{F_PLACE}}，开关类 {{F_ART}}，隐含步骤 {{F_IMPL}}。(d) BDDL 目标里的谓词：{{PRED_TYPES}}，共 {{PRED_TOTAL}} 个。*

- 按示范数，1 段的 {{MD1}} 条，2 段的 {{MD2}} 条，3 段的 {{MD3}} 条，4 段的 {{MD4}} 条。
- 1 个子任务的 {{M1}} 个任务是单个开关类动作（开关抽屉、微波炉、炉子）、推盘子（没有抓取）和平底锅任务。平底锅任务 {{PAN_N}} 条示范里一半有"抓锅"、一半没有，打平时最常见序列取了没有抓取的那种，所以算作 1 段（见 3.2）。论文附录 B 的"1 个子任务 15 个任务"包含这个任务。

### 3.2 同一任务内的一致性

![序列一致性](figures/fig05_consistency.png)

*图 5　{{SHARE1}} 个任务的 50 条示范完全一致，没有画出；这里是其余 {{NVAR_TASKS}} 个任务，不一致的示范按原因着色。平底锅任务按"有抓取"算作这个任务的结构。*

{{NVAR_TASKS}} 个任务里共有 {{NVAR_DEMOS}} 条示范的序列和本任务最常见的不同。逐条列出：

{{TABLE_VARIANTS}}

- **顺序翻转（{{V_ORDER_LOSS}} 条）。** 谓词达成后中途断开过，完成时刻要等它重新稳定，于是排到了后面的子任务之后。把每个目标谓词改按第一次成立的时间排，这 {{V_ORDER_LOSS}} 条都恢复成最常见的序列。按任务看：
  - 两个叠碗任务 {{V_STACK}} 条：On(上碗, 下碗) 第一次成立后断开过，重新稳定时已经开始抓下面的碗。
  - 白杯 + 布丁 {{V_MUG}} 条、两个摩卡壶 {{V_MOKA}} 条：第一个物体的 On 断开过，重新稳定时已经在处理第二个物体。图 11 a 那条只断了 1 步。
  - 开抽屉放碗 {{V_DRAWER}} 条：抽屉退回 14 cm 以内，碗放好以后才又拉过 14 cm（图 11 b）。
- **按第一次成立也是这个顺序（{{V_ORDER_FIRST}} 条）。** 两条是抽屉在碗放进去之后才拉过 14 cm。一条是白杯松手时 On 还不成立，放完布丁后夹爪又碰了白杯一下，On 才成立。按谓词算顺序没错，但"抓 X"那一段把别的动作也包了进去。
- **漏了抓取（平底锅 {{PAN_MISSED}} 条、番茄酱 {{KETCHUP}} 条）。** 见图 11 d。
- **漏了隐含步骤（{{V_IMPL}} 条）。** 见图 11 e。

### 3.3 时长和边界位置

![时长和边界](figures/fig06_timing.png)

*图 6　(a) 各类子任务的时长。(b) 边界在示范里的相对位置。(c) 目标完成后还录了几步。*

- 示范长度中位 {{T_MED}} 步（{{T_MED_S}} s），最短 {{T_MIN}} 步，最长 {{T_MAX}} 步。
- 子任务时长中位：抓取 {{D_GRASP}} s（含伸手），放置 {{D_PLACE}} s（含搬运），开关类 {{D_ART}} s，隐含步骤 {{D_IMPL}} s。
- 两段式任务（抓 → 放，{{GFRAC_N}} 条示范）的边界中位在示范的 {{GFRAC}} 处，5–95% 在 {{GFRAC_P5}}–{{GFRAC_P95}}。最后一个子任务的结束点中位在 {{LFRAC}} 处。
- 目标完成后还录了中位 {{TAIL}} 步，5–95% 在 {{TAIL_P5}}–{{TAIL_P95}} 步，最多 {{TAIL_MAX}} 步。也就是说，录制基本都在目标达成后 10–12 步结束。
- 短于 5 步（0.25 s）的子任务有 {{SHORT_N}} 个。这么短的时间里做不完一次伸手抓取或搬运放下，所以都是标注造成的：{{SHORT_ORDER}} 个在顺序不同的示范里，{{SHORT_SPLIT}} 个在抓取段被拆开的示范里，{{SHORT_FG}} 个在误判抓取的示范里，其余 {{SHORT_OTHER}} 个没有逐条查原因。

### 3.4 进度标签

![进度标签](figures/fig07_progress.png)

*图 7　四个任务（1、2、3、4 个子任务）各 50 条示范的进度曲线。同一任务的示范快慢不同，但每到一个子任务结束，进度都落在 k/M 上。*

### 3.5 关键帧画廊

![关键帧](figures/fig08_gallery.png)

*图 8　8 个任务的 demo_0，开始和每个子任务结束时的画面，边框颜色是子任务类型。第 4 行（酒瓶）的"抓酒瓶"边界是误判，见 4.3 和图 11 g。全部 130 个任务的 demo_0 联系表在 `embodied_icl/outputs/subtasks/libero_raw/sheets/<suite>/<task>_demo_0.png`。*

## 4. 检查

### 4.1 重跑

`src/rerun_signals.py` 原样导入标注器，在 CPU 上对 {{RR_N}} 条示范重复 `_label_task` 的步骤，再和存档比较。抓取规则的输入（指垫接触、抬高、距离、夹爪宽度）也单独记下来重新组合，和标注器的抓取标志逐步比较。这些示范包括图 2、3、11 用到的全部示范和 3.2 节逐条查看的几条。4.3 节另外重跑的 {{AUDIT_RR_N}} 条也全部和存档相同（{{AUDIT_RR_SAME}}/{{AUDIT_RR_N}}）。

{{TABLE_RERUN}}

### 4.2 和夹爪对照（全部数据）

CapPro 复现在 M2 做过这项检查，范围是它训练用的 36 个任务、每条示范的第一个"抓 X"。`src/gripper_check.py` 用同样的定义，在全部 130 个任务的原始 HDF5 上检查每个"抓 X"：

- 闭合指令：动作第 7 维从张开（−1）变成闭合（+1）的那一步，取子任务开始之后的第一次。
- 手指停止合拢：闭合指令之后至少 2 步、两指宽度每步变化小于 1 mm 的第一步。
- 抓取段拆开：CapPro 的合并规则（`cappro/code/contextflow/cappro_phases.py` 的 `merge_held_grasp_runs`）。如果从前一段抓取结束到标签用的那段开始，夹爪指令一直是闭合的，两段其实是同一次抓取，边界应退回前一段的开头。

![夹爪对照](figures/fig09_gripper_check.png)

*图 9　(a) "抓 X"结束点减去闭合指令（灰）和手指停止合拢（橙）的步数。(b) 按 CapPro M2 的口径分类。(c) 抓取段被拆开的示范，边界晚了多少步。*

{{TABLE_GRIPPER}}

- 两次检查的结论一致。"抓 X"的结束点是物体真正被抓住的时刻，比闭合指令晚的那 {{G_CLOSE_MED}} 步左右是手指合拢的时间，不是错位。
- 剩下不在 5% 以内的，主要有两类：
  - 按 CapPro 口径的"重新抓取"（子任务里闭合不止一次）{{G_REGRASP}} 个。多数是第一次没抓住，标签标的是成功的那一次。其中也混着"放下后又被误判为抓住"，见 4.3。
  - "手指已经停在物体上、两个指垫同时接触更晚" {{G_LATE}} 个：标签比手指停下晚 {{G_LATE_P5}}–{{G_LATE_P95}} 步（5–95%），差多少取决于用哪个时刻算"抓住"。
- {{G_NOCLOSE}} 个"抓 X"的闭合指令早于子任务开始，都在叠碗和两个摩卡壶任务里：上一段的完成时刻因为谓词晚稳定而推后，越过了这次闭合。另有 {{G_BEFORE}} 个标签早于闭合指令。
- 抓取段拆开的 {{SPLIT}} 条示范分布在 {{SPLIT_TASKS}} 个任务里：{{SPLIT_SUITES}}。其中 {{SPLIT_CAP}} 条在 CapPro 训练集里，CapPro 的阶段文件已修正；其余 {{SPLIT_REST}} 条在存档标签里没有修正。

### 4.3 复查：抓取前面还有一次松开的抓取

查图 8 时发现，Goal「put the wine bottle on the rack」demo_0 的"抓酒瓶"结束时，夹爪并没有拿着瓶子（图 11 g）。原因是备用规则：物体比开始高 2 cm 以上，并且离末端 < 12 cm、或夹爪闭合且 < 25 cm、或碰到夹爪任一部件，就算"抓住"。物体放到盘子、酒架、碗里以后本来就比开始高，松手后夹爪还在附近，这条规则会再次成立。如果这时放置谓词还没稳定，这一段就成了"放置前最后一段抓取"。

为了数清楚，`src/audit_regrasp.py` 找出所有这样的"抓 X"：同一子任务里，标签用的抓取段之前还有一段抓取，中间松开过夹爪。共 {{AUDIT_N}} 个，全部重跑（和存档逐项相同），看边界那一步两个指垫是否接触物体：

| 边界那一步 | 个数 | 说明 |
| --- | --- | --- |
| 两个指垫都接触物体 | {{AUDIT_REAL}} | 真的又抓了一次，标签没问题 |
| 指垫没接触，靠备用规则 | {{AUDIT_FALLBACK}} | 其中 {{FG_OPEN}} 个夹爪是张开的，肯定不是抓住，比真正抓住晚 {{FG_LATE_MIN}}–{{FG_LATE_MAX}} 步；酒瓶 demo_0 是空合，手工确认；其余 {{FG_UNVERIFIED}} 个夹爪闭合，没逐条确认 |
| 物体从不报告指垫接触 | {{AUDIT_NOPAD}} | 无法用这个办法判断 |

所以确认的误判是 {{FG_N}} 条（{{FG_OPEN}} 条夹爪张开 + 1 条手工确认）。备用规则要求物体比开始时高 2 cm，物体第一次被拿起之前不会满足，所以只有同一物体之前已经被拿起过的"抓 X"会受影响。这样的"抓 X"除了上面 {{AUDIT_N}} 个，还有 {{PREV_SUB}} 个是在更早的子任务里拿起过，都在顺序翻转的示范里，已经算在那一类。

### 4.4 和人手示范对照（LIBERO-Ego）

LIBERO-Ego 的人手示范由 `embodied_icl/eicl/libero_ego_segment.py` 切分：从拇指和食指指尖的距离里找出捏合（抓住 → 松开），再分配到同一任务机器人标签的最常见序列上。每个"抓 X"用一次捏合，开关类用 0–2 次，推盘子这类用 0 次。捏合次数能这样分配完，才算对上。捏合是从人手轨迹里单独检测的，不看机器人标签，所以对上的比例能说明机器人标签的段数和顺序与人做同一任务时的动作结构一致。

{{TABLE_EGO}}

没对上的 {{EGO_BAD}} 条在 {{EGO_BAD_TASKS}} 个任务里。这些任务都没有开关类子任务，没对上的示范检测到的捏合都比"抓 X"的个数多 1–2 次：

{{TABLE_UNMATCHED}}

![人手和机器人按子任务对齐](figures/ref_a3_human_robot_alignment.png)

*图 10　（来自 `embodied_icl/figures/a3_human_robot_alignment.png`）同一任务的人手示范和机器人示范，在同一串子任务结束时的画面一一对应。*

### 4.5 看图

- embodied_icl 当时抽查了 4 张机器人联系表和 2 条人手示范的切分画面，都对（`embodied_icl/PROGRESS.md`）。
- 本报告图 2、3、8 共 11 条示范的关键帧，我逐张看过。10 条的画面和子任务名一致：抓取结束时夹爪在物体上，放置结束时物体在目标位置，开关类结束时炉子已亮、抽屉已拉开或关上、微波炉门已关上。剩下 1 条是图 8 第 4 行的酒瓶，"抓酒瓶"结束时夹爪没有拿着瓶子，由此查出了 4.3 的误判。

## 5. 已知问题和局限

![边界情况](figures/fig11_edge_cases.png)

*图 11　(a)–(e)、(g)、(h) 是标签和实际不一致的几类，(f) 是规则按设计处理的情况。红虚线是实际发生的时刻，黑虚线是标签用的时刻。*

| 问题 | 示范数 | 原因 | 可以怎么改（本报告没有改） |
| --- | --- | --- | --- |
| 子任务顺序和多数不同 | {{V_ORDER}} | 完成时刻要求谓词一直为真到结束，中途断一下就推后（{{V_ORDER_LOSS}} 条）；或谓词本来就按这个顺序成立（{{V_ORDER_FIRST}} 条） | 对短暂断开去抖，或对"已完成的谓词又断开"单独处理。不能简单改成按第一次成立：{{LATE_DEMOS}} 条示范有谓词先成立后断开，一半的差距不超过 {{LATE_GAP}} 步（{{LATE_GAP_S}} s），像是放下时的抖动，改了会把这些边界都提前 |
| "抓 X"结束点晚了 {{SPLIT_MIN}}–{{SPLIT_MAX}} 步 | {{SPLIT}} | 抓着物体时指垫接触断开超过 10 步，抓取段被拆开 | 全数据套用 CapPro 的合并规则（夹爪指令一直闭合就合并）；CapPro 已对它用到的 {{SPLIT_CAP}} 条这样做 |
| "抓 X"是误判（放下后又判成抓住） | {{FG_N}}（另有 {{FG_UNVERIFIED}} 条可疑） | 物体放到比开始高的地方，松手后夹爪还在附近，"抬高 + 离末端近"的备用规则又成立 | 备用规则只用到第一次抓住为止，或要求夹爪闭合、物体跟着末端移动 |
| 漏了"抓 X" | {{MISSED}} | 平底锅、番茄酱被拖着走：没有两个指垫同时接触，也没抬高 2 cm | 放宽备用规则，例如"夹爪闭合 + 接触 + 物体跟着末端移动"；要检查会不会把推动误判成抓取 |
| 漏了隐含步骤 | {{V_IMPL}} | 只比较首末两步，抽屉在最后一步退回 14 cm 以内 | 改成和最后一个目标完成时的取值比较 |
| 极短的子任务（< 5 步） | {{SHORT_N}} 个 | {{SHORT_ORDER}} 个在顺序不同的示范里，{{SHORT_SPLIT}} 个在抓取段拆开的示范里，{{SHORT_FG}} 个在误判抓取的示范里，{{SHORT_OTHER}} 个没逐条查 | 前三类改好后再看剩下的 |
| 没用示范自己的 XML 重置 | {{XML_FALSE}} 个任务 | 录制的 XML 重置报错，回退到 BDDL 模型 | 修物体名映射后重跑这 4 个任务 |

其他局限：

- **粒度是固定的。** "抓 X"包含伸手，"放 X"包含搬运和放下；松手、收回不单独成段，目标完成后的那一截不属于任何段。
- **隐含步骤只覆盖抽屉、门和开关**（Open、TurnOn 两类谓词）。挪开挡路的物体这类没写进目标的步骤检测不到。
- **单段任务没有内部边界。** {{M1}} 个任务只有 1 段。CapPro 用到其中 3 个，按第一次接触把它们拆成两段（`cappro/data/phases/first_contact.json`）。
- **只对成功的示范有意义。** StepLabeler 只读仿真状态，可以直接用在策略回放上。但段内进度按时间均分，默认这一段最终会完成，失败回合需要另外处理。

## 6. 谁在用这些标签

| 使用方 | 用法 | 是否修正了第 5 节的问题 |
| --- | --- | --- |
| CapPro 复现（`cappro/`） | 36 个训练任务 {{CAP_EPISODES}} 条示范的阶段边界和阶段描述（`data/phases/phases.json`、`data/captions/`） | 修了抓取段拆开（{{CAP_CORR}} 条）；顺序不同的 {{CAP_ORDER}} 条和漏隐含步骤的 {{CAP_IMPL}} 条按子任务名配描述，没改边界；误判抓取的 {{CAP_FG}} 条没改；单段任务按第一次接触拆开 |
| critic（`critic/lib/crit/data.py`） | 用 `subtasks[].end` 算真值进度，用于训练和评测 | 没有 |
| LIBERO-Ego 切分（`embodied_icl/eicl/libero_ego_segment.py`） | 用每个任务的最常见序列分配人手的捏合 | 只用序列，不受边界问题影响 |
| 论文（`paper_icml2027`，第 3.1 节、附录 B） | 引用 6,473 条、1–4 个子任务和 1,989/2,000 | 数字和本报告一致。附录 B 只写了按指垫接触检测抓取，没写抬高备用规则，也没提第 5 节这些问题 |

## 7. 复现

```bash
cd /high_perf_store3/users/fuhu/zero-wam
source embodied_icl/env.sh
# 标签本身（已经跑过。按日志是 130 个任务文件、60 个进程；每个任务画 demo_0 的联系表）
$PY -m eicl.libero_subtasks --out $EICL_ROOT/outputs/subtasks/libero_raw --sheets 1 --workers 60

# 本报告（只用 CPU，只写报告目录）
R=reports/libero_subtask_labels_20261203
MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1 $PY $R/src/rerun_signals.py --extra \
  libero_90/LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate/demo_44 \
  libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it/demo_14 \
  libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it/demo_49 \
  libero_10/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate/demo_35 \
  libero_90/LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray/demo_26 \
  libero_goal/put_the_wine_bottle_on_the_rack/demo_0
PYTHONDONTWRITEBYTECODE=1 $PY $R/src/gripper_check.py
(cd $R/src && PYTHONDONTWRITEBYTECODE=1 $PY audit_regrasp.py specs)
MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1 $PY $R/src/rerun_signals.py --tag audit --only_extra --extra_file $R/cache/audit_specs.txt
(cd $R/src && PYTHONDONTWRITEBYTECODE=1 $PY audit_regrasp.py classify)
cd $R && PYTHONDONTWRITEBYTECODE=1 $PY src/make_report.py
```

## 8. 文件和数字来源

| 文件 | 内容 |
| --- | --- |
| `REPORT.md`、`index.html` | 本报告（html 内嵌全部图片，可以单独打开） |
| `numbers.json` | 报告里的全部数字，以及来源文件的路径 |
| `per_task.csv` | 130 个任务一行一个：成功数、段数、一致性、最常见序列 |
| `cache/gripper_check.json` | 每个"抓 X"和夹爪的对照（{{G_N}} 行） |
| `cache/regrasp_audit.json`、`cache/signals_audit/` | 4.3 节的复查：{{AUDIT_N}} 个"抓 X"的分类和逐步信号 |
| `cache/rerun_check.json`、`cache/signals/*.npz` | 重跑的比较结果和逐步信号 |
| `src/stats.py` | 从 130 个标签文件重算统计；汇总文件 `libero_raw_summary.json` 只用来核对，和重算结果逐项相同 |
| `src/figs_method.py`、`src/figs_results.py` | 画图 |

## 附录：130 个任务一览

"序列一致"是和最常见序列相同的示范数。备注里的数字是示范条数；顺序翻转、漏抓取等的定义见第 3.2、4.2、4.3 节。

{{TABLE_TASKS}}
