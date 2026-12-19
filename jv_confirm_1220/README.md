# Phase 的延迟确认、错抓拒绝与真实位置诊断

[上一轮](https://github.com/stimulus1594/ICL-VLA/tree/9dbdb84c1b0e3ba5ecc8266214450d63c7ad7c62/reports/jv_open_1220) 在新位置出现 42 个人手、47 个机器人请求抓对后提前结束。关闭停止判断的配对轨迹都在下一环境步达到抬升标准。新物体换位后，两种来源各报 34 次完成，各仅 1 次成功。本轮将这些已观察的样例作为开发诊断，不能作为调参以外的独立盲测。

## 冻结范围和调度

Phase 为 partial-1000 EMA、原动作层和定位、jvtx19 的对齐与 jvoc20-state 第 600 步四状态头。上轮开放匹配对照使用第 1,350 步。原始代码为 `24092f4710d72003c5fcde828de817a0b05cdcfb`。[confirm_run.py](confirm_run.py) 复核参数摘要及上游代码。只拟合外接视觉核验器，保持 Phase 权重只读。本轮不更新端到端联合策略。

入口为 `bash jv_confirm_1220/run.sh <role> jvdc20`。同一提交并行执行，需原始数据和共享目录。示范仅输入一段 RGB 视频，按序号指定子任务。动作策略读取当前相机和本体观测，未提供示范动作、状态、来源、任务编号、原始指令或片段真值。三个显式坐标干预分支单列报告。

| role | 卡数 | 工作 | 评测执行上限 |
|---|---:|---|---:|
| guard | 4 | 270 次腕部训练场景采集、示范编码、核验器校准 | 单独计训练 |
| confirm-human | 8 | 人手，60 个常规和 24 个压力测试样例 | 1,008 |
| confirm-robot | 8 | 机器人，相同设计 | 1,008 |
| oracle-human | 8 | 人手，12 个常规正对照和 24 个压力测试样例，五种定位 | 2,160 |
| oracle-robot | 8 | 机器人，相同设计 | 2,160 |

每例含原位与换位，各跑单目标 A、B 和 AB1、AB2、BA1、BA2。共最多 6,336 条仿真执行，按可达性记录实际排除。Oracle 固定从原常规排序每五例取一例，其 Phase 为配对控制，不重复作为独立样本。已知物体新位置和黄油、橙汁两组各来源各 12 例。

阶段 1 和 2 为特征采集与拟合，3 为闭环执行，4 为等待核验器，5 为复核汇总，9 为失败。各评测任务在核验器发布前保留候选停止时刻的视觉特征，之后调用同一个核验函数。发布后从下一样例起直接在线判断并校验与回放一致。online 和 cached 分开计数。参数、训练摘要列表、轨迹与特征保留在各任务私有 out 目录。回传目录为 `reports/jv_confirm_1220/<批次>/`。

## 延迟和拒绝

[confirm_control.py](confirm_control.py) 和 [clock_trials.py](clock_trials.py) 在相同动作前缀上记录每种规则的独立终止点。分支停止后冻结结果，不使用未来观测。其余分支继续执行，不能把不同规则读数计为多条独立轨迹。

- phase 立即采纳首次 DONE。
- one 真实执行一个环境步，重新获取本体观测和腕部图像并复核，历史差分保持五步间距。
- next 在下一次五步重规划时复核。未通过时撤销候选。重复读取同一帧不能用于确认。
- 各自的 _guard 分支再核对请求和手中物体。若不一致、为空手或证据不足，终止并返回 REJECT。拒绝不算成功，不尝试自动重抓。
- free 旁路停止直到环境结束或 125 步。只解释动作执行能力，不统计自主停止率。

[verify_rgb.py](verify_rgb.py) 在冻结 SigLIP 上分别拟合示范与腕部分类器。核验仅看预测的示范时窗和当时腕部图像，不能读取定位器类别、物体坐标、接触真值或真实目标标签。[camera_bank.py](camera_bank.py) 在 object02–04 随机化布局采集腕部图像，用抓持真值构造训练标签。初态 0–23 训练，24–29 校准。视频用独立训练和验证分区。八类监督，腕部另设空手类，黄油和橙汁从本轮拟合与校准排除。校准标准为同类保留率减去两倍异类或空手通过率。该有限类别核验仍可能将未知物体映射为已知类。

## 坐标干预

| 分支 | 动作层所用的初始位置 |
|---|---|
| phase | 原预测 |
| open | 上轮开放匹配预测 |
| true_xy | 真实水平位置加 Phase 预测高度 |
| true_xyz | 请求目标真实三维中心 |
| foil_xyz | 同一视频与序号，故意给出另一候选物的真实中心，检验错抓拒绝 |

真值仅在首帧传给指定干预，仍由冻结动作层闭环控制。先看 free 的抓对与抬升，再看正常停止。若 true_xyz 抬升高而预测位置低，说明定位限制执行。若 true_xy 与 true_xyz 相差大，检查高度。若已通过独立可达性检查而 true_xyz 仍失败，检查抓取点、几何和动作适配。物体中心不保证是最佳接触点。Oracle 成功不能证明识别、索引或纯视频泛化。

## 评分与复核

首先看 complete/n、wrong_done、false_done。以 wrong_veto/wrong_candidate 衡量拦截，以 correct_veto/candidate_would_succeed 衡量误拒。同步比较 complete/lift 和 complete/declared。零分母记为不可估计。成功要求首次稳定抓取正确、物体相对初始高度上升超过 2 cm 并连续抓持达标三个环境步，达标后十步内停止且仍高举正确物体。此处是抓取子任务，不包含放置和长任务。

按来源、场景、输入类型、摆位和物体拆分。报告配对净增净损、初态分组方向、正反顺序与请求切换、两个摆位全对。检查原 Phase 轨迹摘要、初态与首帧的一致性。单轮开发结果不能替代独立保留集、跨种子和外部基线。

```bash
export PYTHONPATH="$PWD/jv_confirm_1220:$PWD/jv_open_1220:$PWD/jv_transfer_1219:$PWD/jv_grounding_1219:$PWD/jv_objects_1219:$PWD/jv_heads_1219:$PWD/jv_gates_1219:$PWD/jv_validation_1219:$PWD/jv_recovery_1219:$PWD/video_icl/code:$PWD/icl/openpi/src:$PWD/icl/openpi/packages/openpi-client/src:$PWD/joint_video_1222:$PWD/joint_video_1222/bc_1217:$PWD/embodied_icl"
python -B -m pytest -q -p no:cacheprovider jv_confirm_1220
python -B jv_confirm_1220/confirm_score.py reports/jv_confirm_1220/jvdc20-{confirm-human,confirm-robot,oracle-human,oracle-robot}
```

## 恢复批次 jvdc20-r2

首批 guard 在拟合前的样本覆盖检查处失败。旧批次的四个执行任务依赖该发布清单，也随之中断。R2 从原始提交 b103ac14 的失败目录只读复制已完成的记录并核对摘要，缺少的分支重新执行。旧文件保留原位置。每份 restored.json 记录复用数量。初次运行和恢复任务不能重复计分。

保持相同 Phase、动作路径、停止规则、模型选择和原评测场景。核验器补充检查每个来源的特征形状和类别覆盖。如果某个腕部类别的训练样本少于 8 帧，或校准少于 2 帧，在对应分区使用补充的摆放、接近高度和手腕姿态重采。只有模拟器确实测到的稳定抓持或空手状态进入监督。未降低原有训练类别覆盖要求。coverage.json 和最终 stats.coverage 报告采样前后各类计数。

执行时即使核验器未发布仍可继续收集，执行结束后若仍不可用则另存 raw 分片及 physical.json。它们只代表物理执行记录，不能用作通过核验的拒绝实验。待全部发布后运行同一复核命令，替换批次前缀为 jvdc20-r2。
