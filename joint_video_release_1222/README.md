# JV-1222 工程与复评结果（candidate-final2）

本次发布包含 8 卡 FSDP 8,000 步真实联合训练、自包含推理包和 B/C/D 独立复评。它保留真实分母和负结果，也保留 D 复评中出现的少量成功；`completion_claim` 仍为 `false`，不把 replay 结果解释为跨任务泛化能力通过。

| 角色 | candidate-final2 结果 | 限制 |
| --- | --- | --- |
| A | 8,000 步联合训练；step 7999 flow `0.220758`、D angle `0.000615`、loss `0.254688`；1/8 GPU 冷启动 finite `[1,50,32]`，endpoint finite `[4,50,32]` | 推理 smoke 不是任务成功率 |
| B | 720/720 unique full-step rows，human/robot 各 360，0 evaluator errors、0 successes | 结果是四任务声明分母；无正能力结论 |
| C | 360/360 unique rows，840 branch outcomes，300-step cap，0 evaluator errors、0 successes | 结果是四任务声明分母；无正能力结论 |
| D | 1,500/1,500 unique cells，human/robot 各 750，0 parse/schema/evaluator errors；first/history/reset/mismatch 成功分别 1/1/0/1 | E51 retry target 与 B converted target 没有 exact scene join，不能做精确配对结论 |

详细状态见 [A 最终报告](A/FINAL_REPORT_CN.md)、[A 审计](A/audit/final_status.json)、[completion matrix](A/audit/completion_matrix.json)、[combined audit](A/audit/final2_combined_audit.json)、[B 报告](B/report/final2_full_report.md)、[C 报告](C/report/final2_full_report.md) 和 [D 报告](D/report/final2_full_report.md)。模型包位于 [A/snap/candidate-final8000](A/snap/candidate-final8000)，handoff marker 为 [exchange/candidate-final2.json](exchange/candidate-final2.json)，树 SHA256 为 `bdf11ef9795a276afa3b1bfc66c691a47182deff8f6eeb9975e1392e6c382bf3`。

D 的完整去重审计为 [D/audit/d_final2_full_recount.json](D/audit/d_final2_full_recount.json)：六个 full-final2 worker 目录共 1,580 行，80 个重复 cell 经递归 recount 排除；旧 `formal-final1-cap5*` 和 `final2-skip-index*` 目录没有计入。selected denominator 的首试 1,500 条，history/reset/mismatch 各 1,499 条；首试成功 cell 不产生 retry arms。D 结果不能替代 exact D-to-B scene join。

[`joint_1222_evidence.zip`](joint_1222_evidence.zip) 是只读证据快照，包含 candidate-final2 marker、训练指标、冷启动审计、B/C/D final2 报告和重算审计，不包含完整参数树或训练样本。校验：

```bash
sha256sum -c joint_1222_evidence.zip.sha256
unzip -tq joint_1222_evidence.zip
```

候选树指纹仅用于识别本地工件；不表示模型参数已上传。当前没有执行自动上传或 push。
