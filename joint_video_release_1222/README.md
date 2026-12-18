# JV-1222 阶段性工程结果（2026-12-17）

本次发布的是训练、数据适配和推理路径的工程证据，**不是正式闭环能力验收通过的声明**。完整模型权重、优化器状态、训练视频、配对样本、阶段标签和失败历史训练记录均不上传；本地约 43 GB 的工作目录不整体纳入仓库。

## 已有证据

| 角色 | 已完成内容 | 尚缺内容 |
| --- | --- | --- |
| A | 8 卡 FSDP 联合训练 1,000 步；step 999 flow loss 0.408648、D angle loss 0.001507；保存后单卡/八卡冷启动输出有限的 `[1,50,32]` 动作 | B/C/D 对同一候选的正式能力验收 |
| B | 1,516 条人手/机器人 RGB 配对（train 1,225、dev 291）；严格同场景对为 0，未把 428 个困难负例候选冒充严格配对 | 正确/错配/无视频条件的双来源正式闭环结果 |
| C | 4,000 行阶段标签核验，3,980 行匹配、20 行 unknown/masked，其中 1,932 行含近似时间轴映射 | 自动定位、序号/名称请求与真实执行结果 |
| D | 训练分区 1,004 条真实失败历史完成适配；candidate-final1 已完成 1,500-cell 五步 capped formal replay（全量分母、三 retry 臂、0 evaluator error） | 完整任务成功率与 D↔B exact scene join 仍未完成 |

A 的四路径 endpoint smoke 输出有限的 `[4,50,32]` 动作，覆盖 human AUTO、robot ordinal 和双来源 history 路径；C 的 candidate-final1 contract smoke 也通过 AUTO、ordinal、invalid request 和空 history 路径。另完成 B 24 条 task-limited 真实 LIBERO replay（200 步上限，0 success、0 evaluator error）、C 8 条真实视频 readout、D 4 条 history retry smoke。B 的独立 bc17r0/r1 又完成 40 groups/120 arms/120 录像，0 evaluator error、0 success，并通过 strict split、batch、alignment、inheritance、recipient loader 审计；r1 训练行数和真实 RGB/tail-mask 接口已由 A 复核。它们保留真实分母，不能替代全量成功率评测。D 历史没有与 B target 可证明相同的 scene key，因此只用于 history/angle 辅助监督，不能当作精确动作目标配对。

## 报告与快照

- [A 工程报告](A/FINAL_REPORT_CN.md) · [训练、冷启动与限制](A/audit/final_status.json) · [合同审计](A/audit/contract_audit_final.json)
- [B 阶段报告](B/report/CONCLUSION.md) · [配对统计](B/report/task_counts.csv)
- [C 标签核验报告](C/report/labels_report.md) · [标签汇总](C/report/labels_stats.json)
- [D 进度与失败采集修正](D/PROGRESS.md)
- [B/C/D partial replay summaries](B/report/partial_replay.md) · [B task-limited replay](B/report/task_limited_replay.md) · [B bc17r0 report](B/report/bc17r0_report.md) · [B bc17r1 integration](B/bc_1217/snap/pairs-bc17r1/INTEGRATE_A.md)

[`joint_1222_evidence.zip`](joint_1222_evidence.zip) 是最新生成的只读证据快照，共 141 个条目，包含报告、训练损失记录、partial/capped replay、演示录像、审计、bc_1217 预检源码和交接清单，不包含交接清单所引用的参数树或训练样本。包内仍明确区分完整验收与 capped/partial 证据；B/C/D 的完整任务成功率验收尚未完成。

D 的 candidate-final1 capped formal replay 已写入本机证据目录：`D/audit/d_formal_cap5_final.json`、`D/audit/d_formal_cap5_recount.json` 和 `D/report/formal_cap5_report.md`。独立 recount 验证 2×10×15×5 = 1,500 个唯一 cell，human/robot 各 750，0 个重复或缺失，6,000 条五步轨迹均 finite 且无 evaluator/schema 错误；所有首试和 retry arm 均未在五步 cap 内成功。该结果不构成完整 LIBERO 任务成功率声明，D E51 target 也仍没有可证明的 B scene join。

快照记录的合同为 `9a3ef47f306fa05428e6bdbd2e9df97f186338db3db6ab655c3d988db7fec1a0`，候选树指纹为 `a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`。这些指纹用于识别当时的本地工件，不表示 GitHub 含模型参数。独立发布的源码可能包含快照生成之后的工程修正，不能用旧指纹替代对新工件的校验。

## 下载与校验

ZIP 使用 Git LFS，克隆后执行 `git lfs pull`。在本目录执行：

```bash
sha256sum -c joint_1222_evidence.zip.sha256
unzip -tq joint_1222_evidence.zip
```

SHA-256：见 [`A/joint_1222_evidence.zip.sha256`](A/joint_1222_evidence.zip.sha256)。

本目录的 `.gitignore` 仅允许显式列出的报告、审计和源码进入 Git，排除本地 checkpoint、训练数据、缓存及正在生成的轨迹。原始工作文件保持不变。
