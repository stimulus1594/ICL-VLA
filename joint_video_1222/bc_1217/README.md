# JV-1222 · 12 月 17 日 B、C 两机补充任务

[工程快照 775923e](https://github.com/stimulus1594/ICL-VLA/tree/775923ec7f983f74ca08b04044100b5aca94446d/joint_video_release_1222) 有 1,000 步联合候选和冷启动记录，尚未提供正式闭环能力成绩。本次只给 B 和 C 分配工作。两机可以立即并行，不占用 A 或 D，不替换权重。

| 角色 | 当晚要交给 A 的内容 | 开发集诊断 |
|---|---|---|
| [B](B/GOAL.md) | 无跨集合污染的支持表、分半批次、真实动作掩码、起点继承审计 | 两种来源分别验证正确、错配、空视频，40 组 × 3 = 120 次 |
| [C](C/GOAL.md) | 双时间轴标签、指定请求与停止监督、真实执行入口 | 40 次 AUTO 和 80 组 × 3 次指定执行，合计 280 次 |

**每次只输入一条 RGB 示范。** 训练中可在不同样本比较两个来源的特征。部署不需要另一条视频、动作、轨迹、任务文本或来源标志。正式策略仍由 A 在同一棵参数树内联合训练。任何数据修复都不会自动改变已有权重。

## 复制指令

两台均在 `joint_video_1222/bc_1217/` 下打开独立服务器 Codex 会话。先发两条指令，各机只发自己的那条。需要原始服务器的 OpenPI、LIBERO、数据与可读的开发候选。仅更新此任务快照，不切换共享训练目录中的分支。

### B

```text
/goal 执行 JV-1222 的 B 机补充任务。先读当前目录 README.md 和 B/GOAL.md，运行 python3 dispatch.py B。立即修复支持视频跨集合引用、训练批次排列、查询时间和动作掩码，先交可供 A 接入的小样和回归测试。并行只读核验起点继承，使用本机 8 张 H20 在开发集完成 120 次单视频闭环对照。分开报告人手和机器人。持续跟进至独立复算、封存和交付，保留失败。禁止改 A/D、覆盖旧候选、独立训练部署策略或自动推送。
```

### C

```text
/goal 执行 JV-1222 的 C 机补充任务。先读当前目录 README.md 和 C/GOAL.md，运行 python3 dispatch.py C。立即修复真实视频和目标时间轴映射、有效槽位与名称解析、指定执行和 ready/done 监督，先交可供 A 接入的小样和回归测试。用本机 8 张 H20 完成 40 次 AUTO 和 240 次指定闭环开发评测。必须实际执行并按环境独立评分。持续跟进至复算、封存和交付。禁止改 A/D、覆盖旧候选、调用真值控制策略或自动推送。
```

## 预检、输入与恢复

先读 [联合接口](../INTERFACE.md)、[总任务书](../GOAL.md) 和本机补充任务书。本次使用专属目录和开发样本。ROLE 先在各机分别设置为 B、C。以下命令在 Bash 中执行。

```bash
set -eo pipefail
: "${ROLE:?先执行 export ROLE=B 或 export ROLE=C}"
case "$ROLE" in B|C) ;; *) exit 2 ;; esac
export ZW_ROOT="${ZW_ROOT:-/high_perf_store3/users/fuhu/zero-wam}"
export J22_ROOT="${J22_ROOT:-$ZW_ROOT/joint_video_release_1222}"
export WORK="$J22_ROOT/$ROLE/bc_1217"
export OPENPI_PY="${OPENPI_PY:-$ZW_ROOT/conda_envs/openpi/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK"/{code,audit,logs,snap,report}
"$OPENPI_PY" test_bc.py -v
"$OPENPI_PY" dispatch.py "$ROLE"
"$OPENPI_PY" dispatch.py "$ROLE" --jsonl > "$WORK/audit/dev_plan.jsonl"
```

- `dispatch.py` 只生成分片或验证已有交接，不启动 GPU。附带 CPU 修复函数和检查器。服务器 Codex 在本机 code 目录基于已有工程完成实际适配、驱动、日志和报告。记录原始 Git 版本和新增代码 SHA、GPU UUID/PCI、EGL、进程、磁盘、时间、首批吞吐及预计完成时间。只用调度器分配的设备，每槽独立进程。核查渲染和颜色；黑屏、模型异常、缺数据不得记为策略失败。按组原子写文件、断点核验，不停止其他作业。
- 用 `python3 dispatch.py "$ROLE" --verify pairs-r2.json` 查看真实的快照相对路径。同理检查 labels-r3.json、candidate-final1.json。使用当前 plan.fingerprint()，不得硬编码旧合同或跳过哈希不一致。12 月 17 日快照候选树为 `a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`，只作开发基线，权重不在 GitHub。确认本机正式载入的代码及依赖 SHA。若有新候选，只能在另一个独立目录运行，先与对机约定同一 SHA。若权重不可读，先完成数据、CPU 回归、前置状态及评测器联调，报告具体缺口，继续推进独立工作。不要用另一策略补数。
- 两台先各自独立准备。B 按 4 个已见任务各取最小 5 个有效 dev 支持键，按每个任务每种来源的原始编号排序去重。人手限 demo_40–49，机器人限 dev 轨迹；排除同查询初态。将任务、来源、rank、原始键、RGB 哈希和预处理版本固定为 dev_support.json。C 可先按同规则产生并逐条核对，B 一经发布则以双方核验后的映射为准。严禁访问四个正式留出任务开展本轮调参。开发指标不并入正式十项主检验。
- 同一场景使用同一支持 SHA、初态、等待 10 步、每 5 步规划、空指令、10 次去噪迭代、同一 first_seed 与 reset_seed。每次调用前新建场景或完整恢复家具 RNG。每一分支从独立的空历史、清零 done_streak 和重置策略 RNG 开始。未执行的预测不得写入历史。本轮不调用历史增强或外置辨识器。完整记录实际执行命令和对应状态。
- 截止按北京时间。12/17 19:00 前先交小样与风险，21:30 前争取完成适配器与真机房仿真试跑，12/18 09:00 前归档开发对照。晚启动时直接并行补齐。出现延误先交已核验的小样和阻塞说明，不把等待其他机器当作唯一任务。

## 两机交付与一致性

1. 在各自 `$WORK/snap/` 内创建不可变快照。B 交 pairs-bc17r0、pairs-bc17r1，C 交 labels-bc17r0、labels-bc17r1。示例：`python3 ../handoff.py seal B pairs bc17r0 bc_1217/snap/pairs-bc17r0`。C 对应角色 C 和 labels。不得覆盖旧标记。新版本用新编号。只有完整通过检查才发布 r1。A 需主动核验并在自己的新副本中接入，不能把“文件已发布”等同于“模型已采用”。
2. 各机 report/meta.json 含 role、split=dev、contract、model（实际加载的候选树 SHA256）、inference_code（推理入口 SHA256）。report/dev.jsonl 每行保留 dispatch.py 的全部字段，新增 model、support_sha、scene_sha、outcomes（按 conditions 中所有名称给出是否成功的布尔值）。B 增加 wrong_sha。B 正确分支与 C AUTO 增加 first_sha。C 指定增加 prefix_sha。无效请求、拒绝、提前停止与执行失败应附原因，缺失数据或程序异常不得填布尔值冒充完整。SHA 均为 64 位小写 hex。
3. support_sha 为预处理后 [16,224,224,3] uint8 RGB 的 C 顺序连续字节 SHA256。scene_sha 使用 set_init_state 之后按 body_pos、body_quat、仿真扁平状态顺序拼接的 little-endian float64 C 字节计算。first_sha 使用字节串 `bytes.fromhex(scene_sha) + bytes.fromhex(support_sha) + np.asarray(sent,dtype="<f4").tobytes() + bytes([int(success)])`，sent 仅含实际执行的 [N,7] 命令。另存各次规划输入哈希和 rollout 录像。
4. 运行 `python3 check_dev.py "$WORK/report"`。两台完成后在分发端执行 `python3 check_dev.py /path/to/B/report /path/to/C/report`，复核同一权重和 40 条共同 AUTO 轨迹。若结果不一致，先查加载路径、预处理、采样种子、会话状态和缓存。保留原始记录，禁止用他机结果覆盖本机数据。
5. 各机输出独立的修复代码、给 A 的接入说明和测试、开发结果、日志、中文报告、风险未决项、校验值与离线包。原始数据、权重和私有路径保留在本地。不得将 dev 封存为正式 video-final1 或 index-final1。A/D 无需为这次分发重启。
