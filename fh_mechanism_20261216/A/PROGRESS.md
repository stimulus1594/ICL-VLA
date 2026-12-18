# A 角色进度

UTC：2026-12-16T11:21:00.513984+00:00

主机、显卡 UUID、PCI、进程及私有路径仅记录于本机 audit_v3。代码来源 git d7c4886c00236a6490fc883e4076fa3a58171696；协议 `26326272d49b9934dbbd6dcc59d1401ad541a4452fa62b7a904e46cfe9cb73bc`；冻结检查点清单 SHA256 `17dd56186422eec752f0d9dd4df5ce6b6c2fdc653b486662a4e0c5fedbd6ca84`。

v1/v2 工程记录保留；因环境复用、原始证据不足及统计问题，不作正式交付。v3 在独立目录 outputs/v3 中逐初态建立并关闭环境；八路 EGL 原始锚点通过。六任务 × 验证初态 30、31 工程门通过，120 次 KV/同噪声动作/重复查询完全一致。只训练离线岭回归读出。

运行：`source code/env.sh`，`python code/probe_launch.py all`。状态：`python code/probe_launch.py status`。原始分片来自 plan.cells(A)，含 300 正式场景、2340 带符号条件、4 跨卡副本。代码快照和 SHA256 位于 audit_v3/frozen_code.json 与 code_snapshot。

终态：正式 fit/val/test、副本、逐样本原始证据审计、冻结线性读出、中文报告与离线包均已完成。完整独立复核见 `audit_v3/verify_full_final.log`，原有 `review.py` 见 `audit_v3/review_final.json`；三角色 `complete_family=false` 仅表示本机按要求只交付 A。
