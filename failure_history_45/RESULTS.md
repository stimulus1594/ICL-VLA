# Failure History ±45°：8×H20 完成结果

2026-12-15 已完成 M0–M4：6 个正式任务、90 个初态、五组各 77 个配对重试，以及 4 个独立跨卡复核。冻结使用 E51-H 9999，原实验实现和模型权重保持不变。

| 第二次尝试条件 | 成功 / 实际首败 | 成功率 |
|---|---:|---:|
| empty 空历史 | 6/77 | 7.79% |
| own 完整首败 | 28/77 | 36.36% |
| same 同向 25 步 | 5/77 | 6.49% |
| opposite 反向 25 步 | 3/77 | 3.90% |
| fit 显式校正 | 68/77 | 88.31% |

完整历史的原有效应精确复现。短历史主比较 same−opposite 为 +2.597 个百分点，双侧精确 McNemar p=0.6875，任务内配对重采样 5,000 次的 95% 区间为 [−3.9,+7.8] 个百分点；本轮未显示短历史的成功率收益。显式校正明显优于短历史，支持保留简单几何基线。

4/4 跨卡复核的轨迹摘要、历史命令/状态哈希和前五步命令全部精确一致；全部 90 个查询的旧轨迹摘要复现，检查点及输入共 72 个文件的内容、大小和修改时间均保持不变。

- [中文实验报告及四项结论](results8_verified/CONCLUSION.md)
- [统计报告](results8_verified/report.md)、[配对统计](results8_verified/pairs.csv)、[机器可读指标](results8_verified/metrics.json)
- [M0–M4 验收清单](results8_verified/AUDIT.md)、[跨卡复核](results8_verified/replica_check.json)
- [全部正式结果与日志](results8_verified/)、[预检故障原始记录](results8/)、[工程进度与修复](PROGRESS.md)
- [原始运行目标](GOAL.md)、[实验设计说明](README.md)、[输入来源与原始文件指纹](SOURCE.json)

![五组成功率](results8_verified/figures/success_rates.png)

本目录中的原始方案文件保留实验启动时的内容和指纹；完成结果以本页及链接的报告为准。有效实验轮耗时 21 分 6 秒，实际 CUDA/EGL 映射和两次预检修复过程详见中文报告。
