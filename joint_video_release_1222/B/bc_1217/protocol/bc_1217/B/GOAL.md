# B 机 · 先修训练批次，再用独立视频做闭环对照

设置 `export ROLE=B`，按 [本轮说明](../README.md) 准备目录和预检。今天优先让 A 拿到可以真正用于训练的样本、清晰的起点核验结果和新的 loader。不接管 A 的训练，不重写旧快照。

## B0　先交一份小样

- 用动态合同验证 pairs-r2.json 和 candidate-final1.json。前者可能实际指向 snap/pairs-r1，解析标记里的 relative。读取 pairs.jsonl 和 adapter.py 做输入统计。原证据为 1,516 个配对，训练 1,225、开发 291，428 个同场景候选，严格对 0。逐项重算，不按上述数字填表。确认四个留出任务均不进入开发和训练。
- 先输出独立的 dev_support.json 和最少 16 对样本。模型每一行只含一条视频。人手和机器人都是单独预测同一个机器人查询目标。A 的单样本推理 API 不增加第二个支持视频参数。将两个不同语义组、首中末时刻、短轨迹掩码和 GPU 小样结果一起交给 A。发布 pairs-bc17r0，不等全量评测。
- 同时只读核实 A 当前加载路径的风险。在本机独立副本上用同一 vid_a_robot/s42/19999 比较旧 merge_pretrained 与严格 merge_base 的非 joint 参数，按 dtype 对齐后报告每层哈希、最大差和丢失比例。若相同代码环境可用，用训练任务一条机器人 RGB、同噪声，关闭新增残差后比对原始首五步动作。确认 A 实际运行版本前只给风险和证据，不替 A 断定 final1 损坏。

## B1　修复配对和数据泄漏

旧 [B/build_pairs.py](../../B/build_pairs.py) 在完整任务列表上取下一 episode，train/dev 边界可能交叉。用绝对路径指向已核验的旧清单，输出文件必须新建。

```bash
info=$("$OPENPI_PY" dispatch.py B --verify pairs-r2.json)
relative=$(printf '%s' "$info" | "$OPENPI_PY" -c 'import json,sys; print(json.load(sys.stdin)["relative"])')
export OLD_PAIRS="$J22_ROOT/B/$relative/pairs.jsonl"
"$OPENPI_PY" bc_batches.py "$OLD_PAIRS" "$WORK/code/pairs_candidate.jsonl"
```

1. [bc_batches.py](../bc_batches.py) 以 target 的 split 分桶，重新分配同桶另一条机器人支持，重写关联元数据和指纹，并移除未核验负例。此文件是中间版本。另按真实帧 SHA 和初态检查重复，检查人手编号 0–39 训练、40–49 开发。原库的首末帧摘要不能替代完整 RGB 审计。严格反事实对要有同场景、等价初态和不同目标的证据。找不到时如实报告 0。
2. 按 epoch/step 变化抽样时刻，不再用固定 idx 唯一决定目标帧。显式回传 adapter.target 的 step_mask，不得用全真替代 padding。传给 C 的索引含真实 human_key、robot_key、target_key、原始 episode、帧映射、split 与原图 SHA。C 将按这三个键分别解码标签；禁止给两个来源复制同一份分段标签。
3. 交给 A 的 loader 必须提供两种同权重可切换的训练设置。mix 的对齐权重为 0，paired 的对齐权重沿用 0.10。同一个随机批次可以直接做 loss/梯度对比。不要在 B 私自训练两份模型。默认按照 H₀…H₁₅、R₀…R₁₅ 排列。两半正例 j 一一对应且各含至少两种语义。同一目标可多正例。实际分片后需要 all-gather 或等价配对，不能在只有一个来源的卡上直接切半。
4. 至少审计 1,000 个计划 batch 的配对、视频来源、有效负例数、唯一 (target,step) 数、零掩码与末尾掩码。抽取真实批次跑 JAX 对齐梯度，分开统计“无可用正负例”和数值恰好为零。保留旧交错排列应失败的反例。上一轮 592/1,000 个 align 为 0，不得直接归因为单一原因。
5. r1 需包含 pairs.jsonl、dev_support.json、可调用的两个 source 读取器、给 A 的 collate 适配、字段白名单、真实样本测试、严格划分审计和文件 SHA。交接完成后确认 A 能实际拿到正确两个半批及真实掩码。不能只给一个结论文档。

## B2　使用空闲 GPU 进行单视频开发评测

按 [dispatch.py](../dispatch.py) 的 40 个组，每槽 5 组、15 次执行。任务 spatial04、spatial06、object04、object09，初态 30–34，人手与机器人各 20 组。每个组的三次闭环分别为正确视频、同套件配对任务视频、空视频。用同一候选，同一个初态和相同噪声，不额外微调。

- 以 [video_eval.py](../../B/video_eval.py) 为参考，在本机副本替换正式任务清单和旧开发加载器。旧候选入口可能不支持 set_demo(None)，显式构造同形占位 RGB 和 present=False，核实全局 mask 与局部残差均失效，禁止只传黑图。每个分支均清空命令、状态、缓存和停止计数器。AUTO 首次执行不读取任何上一回合输入。若加载入口会把本轮新命令写回历史，先隔离缓存并记录补丁。
- 从同一次正确视频执行另存本地原始轨迹、查询时刻、每 5 步的预测阶段和相机状态哈希，给 C 独立复核。无动作、早停、错目标和超时区分记录。每个来源分别报告三组成功数/20、共同成功、独有成功和反例。只作开发诊断。若 A 尚未发新版，用可验证的 final1 完成首轮诊断，不对留出数据调参。
- 有候选加载失败先查 checkpoint 指纹、部署代码和环境。无法执行时仍完整交付 B0/B1 与可复现故障，不能伪造闭环结果。按 [本轮说明](../README.md) 完成 B 机 report、封存和复算。
