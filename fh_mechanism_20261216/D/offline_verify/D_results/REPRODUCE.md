# D 离线复算

仅统计复算需要 Python 3.10+ 和 NumPy 1.26.4（实际测试环境）；不需要 GPU、权重、数据集、分词器、仿真或网络。可视化另需 Matplotlib。

在解压得到的 D_results/ 目录执行：

```bash
export PYTHONDONTWRITEBYTECODE=1
python verify_files.py
python source/failure_history_mechanism/D/run.py plan .
python source/failure_history_mechanism/D/run.py score . > recount_offline.json
python audit_report.py . --pilot
python audit_report.py . --formal
python render_report.py .
```

score 会重新写 report/metrics.json、counts.csv、primary.jsonl；独立审计将四种来源（原始 JSON 与这三个文件）交叉复算。审计使用 90 个任务×初态块绑定正负角度，在任务内 bootstrap 5,000 次、整块翻号 50,000 次，种子 3716，主比较仅 plus−own / minus−own，统一 Holm。

原始 test/pilot/replica JSON 均保留；replica 不入主统计。跨卡比较只排除 seconds/plan_seconds/empty_seconds/own_seconds 计时字段，其余确定性完整行比较。源码复制保持三个相邻目录，inputs.json 包含冻结权重的 23 文件清单，但不含权重。

重新进行模型评测需原只读运行时及任务书要求的本地资源，参见 source/failure_history_mechanism/D/GOAL.md。精确运行命令见 COMMANDS_RUN.md；环境已迁移时不得在原输出目录恢复。

launch.json 交付版去除主机名、用占位符替代本机 LL 路径；日志仅隐去主机名。此变换不涉及原始实验行及统计。环境本地主机记录留在实验机，不随包分发。

SHA256SUMS.txt 核对包内每个文件；压缩包本身另有 D_results.zip.sha256，放在包外。无检查点、缓存、凭据或自动发布步骤。
