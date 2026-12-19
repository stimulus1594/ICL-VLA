# D · 12月22日联合视频模型交互数据

开始 UTC：2026-12-17T12:00:00Z（由本机工作记录补写）

角色：D。main HEAD 与 HTTPS origin/main 均为 22c7e7e4867fc9914915a56e69a013bd1e620644；SSH 12222 获取曾超时，HTTPS fetch 已核对一致。

已读：joint_video_1222/GOAL.md、INTERFACE.md、EVIDENCE.md、D/GOAL.md。已执行 `export ROLE=D; python3 plan.py D`，固定 1500 个正式首试单元，合同指纹 574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc。

M0/M1：本机 8×H20 空闲；E5.1 索引只读核对完成。训练分区 data/e51 有 540 个 L2 train 场景，训练初态 0–29，角度绝对值 25/28/31；440 个场景有真实 B0 失败，共 1004 条 failure，补偿 expert target 1060 条。未读取 joint_video 第六轮评测作为训练数据，未训练，未上传。

下一步：生成 retries-r0 adapter/manifest，小样先交 A 的本机 exchange 目录；随后完成全量 r1，等待 A 的开发检查点再做同策略补采集。

M1 retries-r0/r1 交接完成：r0 20 条，r1 1004 条。handoff verify 成功，tree SHA 见 exchange/retries-*-handoff2.json。

当前阻塞：A 未发布完整联合 candidate-dev1/final 检查点；只有不完整 params.orbax-checkpoint-tmp-0，不能启动同策略失败采集或正式评测，不能伪造 model SHA。

Robot dev1 first wave (180 rows) was discarded from training/evaluation after audit found the collector recorded abs(angle) while the RotatedActions sign remained init-parity, collapsing +28/-28 into one condition. Rows are retained under runs/dev1_train/robot as a negative engineering artifact. Collector corrected to set explicit requested theta for each 0,+28,-28 condition and a fresh run will use runs/dev1_train/robot_explicit.

M2/M3 进展：A candidate-dev1 tree 1b7f9105…d331f07 已通过 wrapper cold-load + 真实 robot video sample；修复了 A runtime 的标量 count/start/end 和空 history wrapper 兼容问题，仅保留在 D/code，不改 A 树。

robot explicit 开发采集完成 180 条：6已见任务×10 train init×(0,+28,-28)，75 首试成功/105 失败；首轮错误 robot 数据（旧 init-parity 角度 bug）保留在 runs/dev1_train/robot 并排除。human 开发采集正在/已完成同样 180 条，目标是双来源 retries-dev1。

正式计划 formal-r0 已生成 1500 行，包含两来源、10任务、init35–49、0/±18/±42 和 history/reset/mismatch；门控要求 candidate-final1。当前仍禁止用 candidate-dev1 跑正式1,500。


M2/M3 更新：A candidate-dev1 已通过 D wrapper 冷加载和 robot-video sample（tree SHA 1b7f9105…d331f07）；A 原 cold_load_check 有路径/count/start-end 标量 bug，均只在 D wrapper 隔离修正并保留证据。

修正后的同策略 train 开发采集已完成：robot_explicit 180 条（75 首试成功、105 首败），human 180 条（40 首试成功、140 首败），0/±28°各 task/init 唯一覆盖，真实命令与 pre/post 状态一致。旧 robot 180 条 init-parity 错误波次保留但排除。retries-dev1 已 handoff 验证，tree SHA cb703f986f9d2a8b8462788ec26b9a224eb9cfbf09e5e6436aed72e5c177744c。

formal-r0 已生成1500行（human/robot×10任务×15初态×0/±18/±42），code/formal_eval.py 仅允许 candidate-final1，拒绝 candidate-dev1；未启动正式闭环。等待 A 的 candidate-final1 handoff 与冷加载证据。

D candidate-final1 formal cap5 已完成：初始 8-worker shard 后以 16-worker 和 32-worker resume shards 继续，三目录合并后独立 recount 得到 1,500/1,500 个唯一 cell（human 750、robot 750；每任务 150；每角度 300；每初态 100）。first/history/reset/mismatch 共 6,000 条五步轨迹均 finite、无 parse/schema/evaluator 错误，成功数均为 0；角度未进入 policy input。结果是 capped contract/status evidence，不是完整任务成功率；D E51 target 仍无 exact B scene join。证据见 `D/audit/d_formal_cap5_final.json`、`D/audit/d_formal_cap5_recount.json`、`D/report/formal_cap5_report.md`。

M4 candidate-final2 full replay 已完成。六个 final2 worker 目录共写入 1,580 行；独立递归 recount 按 `(source, task, init, angle)` 去重，保留后续 full-cap 行，得到完整 1,500/1,500 cells（human 750、robot 750；10 任务、15 初态、5 角度）。旧 `formal-final1-cap5*` 与 `final2-skip-index*` 目录未计入。所有 selected trajectories finite，0 parse、0 schema、0 evaluator errors；首试 1,500 条，history/reset/mismatch 各 1,499 条（一个首试成功 cell 按 evaluator contract 不产生 retry arms）。结果为 first 1、history 1、reset 0、mismatch 1 次成功，300-step cap。详见 `D/audit/d_final2_full_recount.json`、`D/report/final2_full_report.md`、`D/status.json`。D E51 retry target 仍没有可证明的 B exact scene join，不能将此结果包装成 exact paired capability claim。
