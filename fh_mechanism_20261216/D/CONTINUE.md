# D 已完成：M0–M5 离线交付

本实验已完成，正式驱动和监控已正常终止。不要重启模型评测。

- 正式180次首试，132首败，8分支共1236主执行；pilot104次、跨卡副本64次均排除主统计。
- 所有控制检查通过，8条跨卡带符号副本完整确定性记录精确一致。
- plus−own +25.00pp [17.56,32.80]，minus−own −37.88pp [−45.74,−29.71]，两项Holm p约0.00004；全部负效应保留。
- 实际解压离线6命令已全部通过，236文件哈希与压缩包外SHA验证；屏蔽GPU可复算，不需要模型权重。

交付入口：DELIVERY.md。中文报告：runs/gain_v2/report/CONCLUSION.md。归档：D_results.zip。哈希：D_results.zip.sha256。离线复算证据：offline_verification.json。最终逐项审计：completion_audit.json。

全部过程只写D工作区。源码观测副本 source_v2 与原源码哈希保留，未训练、未读A/B/C结果、未访问其他服务器、未上传。
