# JV-1222 · B 机 12/17 补充任务交付

完成训练数据与 loader 修复，并使用本机 8 张 H20 对同一 final1 开发基线完成 **40 组、120 次真实单视频闭环**。人手和机器人各 20 组，正确、错配、空视频均为 **0/20 成功**。全部失败保留，全部为超时。另一次 pilot 的 3 次运行不计入正式分母。此结果仅作开发诊断，未访问四个正式留出任务调参，也未训练新部署策略。

生成时间：2026-12-17T10:20:30.177104+00:00。Git main：`d5422f1421f1f312711a2d6f6c0496bb8e801a9c`，最终 HTTPS 远端核对相同。模型树 SHA：`a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`；实际推理入口 SHA：`60f2969bf8d8b9873023c136b3c6b8f4e9e8cf3580c247079b5a3776b6fd7845`。合同由当前 `plan.fingerprint()` 动态计算：`9a3ef47f306fa05428e6bdbd2e9df97f186338db3db6ab655c3d988db7fec1a0`。

## 数据修复和给 A 的交接

实测原清单 1516 对，train 1225、dev 291。跨集合机器人支持引用 **72 → 0**；移除 428 个未证实困难负例。没有足够同场景、等价初态、不同目标证据，严格反事实对如实记 **0**。

审计了全部 1516 条机器人轨迹的 top/wrist RGB 和每帧 SHA，完整 actions SHA 联结官方 episode 清单，并审核原始 HDF5 初态。人手审核全部实际使用的预提取 frames16，未声称解码审核整段原始 MP4。跨 split RGB 帧重复与原始初态组交叉均为 0；训练 loader 拒绝读取 dev 支持和目标。

`adapter.py` 返回单条 uint8[16,224,224,3] RGB。`collate.py` 的 32 行顺序为 H0…H15、R0…R15，位置对应同一 (target,step)，每半至少两种语义，字符串和来源只在 loader metadata；actor 只接收数组白名单。epoch/step 改变真实查询时刻，尾部 actions 零填充且 step_mask 为假；不能用全真掩码替代。跨卡先分别 all-gather H/R，再组成两个全局半批。8 个 CPU JAX 设备的 pmap 回归通过。

1000 个计划 batch 共 32000 行，15326 个唯一 (target,step)，1225 条训练轨迹均出现变化时刻；无有效正/负例 anchor 为 0，零动作掩码 0，尾部掩码 10642。另对 3675 个真实首/中/末查询逐一核对掩码，旧交错排列反例会失败。6 项回归通过，独立接收方脚本使用本机原始资产验证了两个半批和 51 个真实掩码查询。`consumer_full_smoke.json` 用 A 的原 CFTransform/CFObservation 得到 [32,50,32] 动作和 [32,50] 真实掩码，其中 10 行有尾部截断。

同一 32 行真实视频、同一候选特征的 JAX 对齐损失 2.515079021，梯度范数 1.034737110；16 个有效 anchor，无无效正/负例。mix 权重 0，paired 权重 .10；对齐分量梯度分别 0 和 0.103502713。全同语义控制的 0 来自无负例屏蔽。此证据不把旧的 592/1000 个零损失归咎于单一原因，也不等于全模型训练比较。

已不可变发布：

| 标记 | 相对 B 路径 | 树 SHA256 |
|---|---|---|
| pairs-bc17r0.json | bc_1217/snap/pairs-bc17r0 | `c459acfa1ff49a6ac61888cba0d0c31df022d58fed32e4157d59f48066644b4e` |
| pairs-bc17r1.json | bc_1217/snap/pairs-bc17r1 | `10a0f75163f8f3d82b7f07b69a13639623a3b205e5aa5fe37dfc9f5f0d45b503` |

r0 的16行清单与32行真实小样分别覆盖不同训练任务子集；二者均来自最终全表，r0 小样不能被假定只引用 r0 的16行清单。r1 包含全部1516行，独立接收方测试与小样重建均以 r1 为准。接收方脚本证明可调用正确半批和真实掩码；**未声明 A 已经采用这些数据训练**。`INTEGRATE_A.md`、字段白名单、timeline_index.jsonl 和 C 查询索引随交付提供。

## 只读继承审计

在本机独立模型上以 seed42 创建树，读取同一 `vid_a_robot/s42/19999`，按原始 dtype 对齐比较全部非 joint 叶子。旧 merge_pretrained 改变 622,925,810/2,088,108,816 个元素（29.8321%），涉及 7 个叶子；严格 merge_base 改变 **0** 个元素。每层哈希、最大差、元素数均在 inheritance_layers.json。

同一真实训练机器人 RGB、同噪声 20261217，禁用新增读取和历史残差后，严格继承路径与原路径的首五步归一化动作逐元素一致，max_abs = **0.0**。另提供 final1 与原始叶子的数值对比，但不能仅据权重差异断言损坏。只读见到的 A trainer 源码调用 merge_pretrained，代码 SHA 已存 trainer_readonly.json；没有完整实际训练执行溯源，不能据此给 final1 的零成功作因果归因。未更新任何候选权重。

## 120 次开发闭环

每种来源、每任务使用初态30–34。每次只输入一条支持 RGB；wrong 使用同来源、同rank的配对任务，空视频用同形占位和 present=False，同时验证64个全局token mask全假、局部残差逐元素为零。每分支新建场景、独立清空缓存/命令/状态/done_streak并重置策略 RNG。等待10步，每5步规划，空prompt，10次去噪，常量空历史。未执行的预测未写入历史。8槽分两波使用，初期两个GPU用于并行只读审计。

| 来源 | 正确视频 | 错配视频 | 空视频 | 正确/错配共同成功 | 正确独有 | 错配独有 |
|---|---:|---:|---:|---:|---:|---:|
| human | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| robot | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |

| 来源 | 任务 | 正确 | 错配 | 空 |
|---|---|---:|---:|---:|
| human | spatial04 | 0/5 | 0/5 | 0/5 |
| human | spatial06 | 0/5 | 0/5 | 0/5 |
| human | object04 | 0/5 | 0/5 | 0/5 |
| human | object09 | 0/5 | 0/5 | 0/5 |
| robot | spatial04 | 0/5 | 0/5 | 0/5 |
| robot | spatial06 | 0/5 | 0/5 | 0/5 |
| robot | object04 | 0/5 | 0/5 | 0/5 |
| robot | object09 | 0/5 | 0/5 | 0/5 |

![按来源分开的开发成功率及精确二项区间](figures/dev_success.png)

120 次均达到空间任务220步或物体任务280步上限，共 **30,000 条实际命令、6,000 次实际规划**。未见无动作运行或提前停止。独立环境重放可在 90 次检查错配任务目标，达成 0 次；其余 30 次缺少相应物体/区域，错目标结果为 null，不能记成未达成。目标失败、超时与错目标判定是不同字段。所有相机非黑屏、动作和预测有限数，120个录像均有实际规划帧加结束帧。

任务内成对重采样5000次（seed1222）的正确−错配/空视频差均为0，percentile区间[0,0]，精确sign检验无discordance、p=1。全零的退化区间**不证明等价，也不证明模型没有使用视频**。每条件20次零成功的双侧95%精确二项上界约16.8%；样本仅4个已见任务，不能外推正式能力。

![真实执行相机首中末帧](figures/rollout_contact_sheet.png)

## 独立复算与 C 接口

`recount.py` 不导入 rollout driver 或策略，按动态 dispatch 验证40组完整字段、模型/入口SHA、support错配、scene/first_sha、sent与NPZ精确一致、N+1状态、每5步查询和图像/状态输入SHA、120个录像帧数。`replay.py` 不调用模型，重新生成场景并只重放已经实际发出的命令，重算原始scene组件、全部状态和每次规划相机哈希，独立调用环境目标评分。120次状态最大绝对差均0，成功标记全部一致。check_dev.py 本机检查通过。

`report/C_correct_traces.jsonl` 给出40条正确分支的查询时刻、预测阶段/状态logits、相机与状态SHA、NPZ/视频位置及first_sha。local eval/arrays保留原始观测；离线包只含本轮生成的评测轨迹与录像，不含原始训练/示范数据或权重。B/C跨机器40条AUTO共同校验需分发端拿双方report执行check_dev；本机未获得C报告，不声明已经跨机匹配。

## 输入异常、范围和未决限制

旧 pairs-r2 标记实际指向 pairs-r1。原目录多出一个 .310.pyc，官方verify报snapshot drift；全部标记声明文件内容均吻合。本机按原标记逐文件重建只读输入副本并通过官方完整verify，未删除旧文件或绕过哈希。最终再次核对候选、r0、r1和恢复输入，均通过。

dev支持按任务/来源固定5个唯一键与RGB SHA。人手使用demo40–44；机器人取排序后最小合法dev轨迹。原始demo30–34被保守排除，完整raw初态与benchmark查询初态无精确hash重合。**raw HDF5与benchmark状态的时间/机器人约定不同，当前证据不能证明更强的语义初态对应关系**；没有伪造同编号映射。此限制在dev_support.json明示。

本次未修改A/D、未替换旧候选、未独立训练部署策略、未推送或上传。离线包中的便携代码与脱敏记录会单独记载原始SHA和转换规则；本地不可变r0/r1仍是精确交接源，不把脱敏包冒充其原树。原始数据、权重、机器名、GPU UUID和私有绝对路径保留本地。

## 验收证据

| 要求 | 状态 | 证据 |
|---|---|---|
| B0 动态合同与输入 | 通过 | logs/final_verify_candidate.log；logs/final_verify_old_pairs.log；audit/pairs_input_recovery.json |
| B0 至少16对先行交接 | 通过 | pairs-bc17r0；32行真实RGB小样；pilot三分支（不计正式120次） |
| B0 只读起点继承 | 通过 | audit/inheritance_layers.json；audit/inheritance_action_check.json；audit/trainer_readonly.json |
| B1 划分、RGB、原始episode和初态 | 通过（初态约定限制见正文） | audit/strict_split_audit.json；robot_rgb_audit.jsonl；human_rgb_audit.jsonl |
| B1 loader、半批、query/mask | 通过 | code/adapter.py；code/collate.py；logs/test_regressions_final.log；logs/test_recipient.log |
| B1 千批、真实梯度、8设备gather | 通过 | audit/batch_audit.json；alignment_gradient.json；gather_test.json |
| B1 r1与接收方调用 | 通过 | pairs-bc17r1；audit/consumer_full_smoke.json（不声明A已采用训练） |
| B2 8槽120次实际闭环 | 通过 | eval/groups共40份；eval/videos共120份；eval/arrays共120份 |
| B2 空视频双屏蔽、独立会话 | 通过 | code/policy.py每次调用断言；空历史；同scene/initial_input哈希 |
| 独立复算、环境重新评分 | 通过 | audit/recount_final2.json；audit/replay共40组；logs/check_dev_final.log |
| 交付原始查询轨迹供C核对 | 通过 | report/C_correct_traces.jsonl；每次实际规划的相机、状态和预测 |
| 跨机器B/C共同AUTO核验 | 待分发端合并 | 本机无C正式报告；保留本机40条first_sha，不以他机结果替换 |
