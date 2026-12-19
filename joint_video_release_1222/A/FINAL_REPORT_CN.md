# JV-1222 A 最终工程与复评报告

本轮从 `vid_a_robot/s42/19999` 冻结起点完成真实联合训练。8 卡 FSDP 训练 8,000 步，B 人手/机器人 RGB action-flow、C 阶段辅助标签和 D 失败 history/angle supervision 在同一参数树中求导。step 7999 的 flow loss 为 `0.220758`，D angle loss 为 `0.000615`，总 loss 为 `0.254688`；Orbax finalize 无错误。

当前推理包是 [`A/snap/candidate-final8000`](snap/candidate-final8000)，handoff marker 为 [`exchange/candidate-final2.json`](../exchange/candidate-final2.json)，树 SHA256 为 `bdf11ef9795a276afa3b1bfc66c691a47182deff8f6eeb9975e1392e6c382bf3`。它是自包含参数树，不依赖旧 base checkpoint。单 GPU 与 8 GPU 冷启动均输出 finite `[1,50,32]`；human/robot、AUTO/ordinal/history endpoint smoke 均输出 finite `[4,50,32]`。

B、C、D 已对同一 candidate-final2 完成各自声明分母的独立复评：

- B：720 个唯一 full-step rows，human/robot 各 360，四个 held-out task、init20–49、correct/wrong/blank，0 evaluator error、0 task success。见 [`B/audit/final2_full_replay.json`](../B/audit/final2_full_replay.json) 和 [`B/report/final2_full_report.md`](../B/report/final2_full_report.md)。
- C：360 个唯一 rows，human/robot 各 180，四个 held-out task、init35–49，AUTO/request/name/wrong-ordinal 共 840 branch outcomes，300-step cap，0 evaluator error、0 task success。见 [`C/audit/c_final2_full_replay.json`](../C/audit/c_final2_full_replay.json) 和 [`C/report/final2_full_report.md`](../C/report/final2_full_report.md)。
- D：2×10×15×5 = 1,500 个唯一 cells，human/robot 各 750。六个 worker 目录原始 1,580 行，80 个重复 cell 经独立递归 recount 去重；旧 cap5 和 skip-index 目录未计入。所有 selected trajectory finite，0 parse/schema/evaluator error。首试 1,500 条，history/reset/mismatch 各 1,499 条；首试成功 1 次、history 1 次、reset 0 次、mismatch 1 次。见 [`D/audit/d_final2_full_recount.json`](../D/audit/d_final2_full_recount.json) 和 [`D/report/final2_full_report.md`](../D/report/final2_full_report.md)。

D 的 E51 retry target 没有与 B converted target 可证明相同的 scene key，因此不能把 D 结果解释为精确 B-target pairing。B/C/D 的复评是完整声明分母的真实 replay 结果，保留了零成功与少量成功的原始结果；本报告不把它们包装成跨任务泛化能力通过，也不设置 `completion_claim=true`。

详细指标、哈希、冷启动、复评分母和限制见 [`A/audit/final_status.json`](audit/final_status.json) 与 [`A/audit/completion_matrix.json`](audit/completion_matrix.json)。证据集合为 [`joint_1222_evidence.zip`](../joint_1222_evidence.zip)。

三角色审计汇总见 [`A/audit/final2_combined_audit.json`](audit/final2_combined_audit.json)。它验证 B/C/D 使用同一 candidate-final2 树并保留各自声明分母；由于 final2 评测扩展了旧 `primary.jsonl` 契约，汇总器明确不伪造旧格式的 paired table。
