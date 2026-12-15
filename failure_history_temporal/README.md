# Failure History · 历史长度与片段位置

[打开 GOAL.md，复制服务器执行指令](GOAL.md)

本轮实测已完成：验证集与 ±45° 正式诊断各 90 个查询条件，另有 4 项跨卡复核。

- [中文结论与分析](runs/temporal_v1/CONCLUSION.md)
- [评测汇总](runs/temporal_v1/report.md)与[完成情况核验](runs/temporal_v1/AUDIT.md)
- [结果图表](runs/temporal_v1/figures/)
- [完整结果包](runs/temporal_v1/temporal_results.zip)与 [SHA256 校验值](runs/temporal_v1/temporal_results.zip.sha256)

目标是在固定的 E51-H 9999 检查点上分离前缀长度、闭爪附近信息和全程时间覆盖，并在验证集单独评估短序列重复采样。上一轮的 [实测结果](../failure_history_45/RESULTS.md) 仅作复现参照。

## 在 8×H20 节点准备代码

若服务器已经有同版本的 `failure_history_45/` 和 `failure_history_temporal/`，直接进入后者即可。否则可从**新目录**稀疏检出这两个子目录。原服务器上的模型、数据、OpenPI 和评测代码继续从原位置读取。

```bash
export GIT_LFS_SKIP_SMUDGE=1
git clone --depth=1 --filter=blob:none --no-checkout \
  https://github.com/stimulus1594/ICL-VLA.git icl-temporal-job
cd icl-temporal-job
git sparse-checkout set --no-cone '/failure_history_45/' '/failure_history_temporal/'
git checkout main
cd failure_history_temporal
bash run.sh plan
bash run.sh h20
```

使用离线包时请解压到一个独立目录，保留两个目录的相对位置。在服务器会话中打开 `failure_history_temporal/`，把 [GOAL.md](GOAL.md) 开头的指令交给 Codex，可在完成自动评测后继续分析和撰写图文结论。

| 命令 | 行为 |
|---|---|
| `bash run.sh plan` | 打印调度，无需模型 |
| `bash run.sh check8` | 测试、输入检查、8 卡渲染预检 |
| `bash run.sh val` | 预检并完成验证阶段 |
| `bash run.sh h20` | 预检、验证、正式评测、跨卡复核与报表。兼容从完整验证阶段继续 |
| `bash run.sh status` | 显示状态和各项进度 |
| `bash run.sh score` | 检查完整结果并重算报表，需要 Python 和 NumPy，无 GPU 推理 |
| `bash run.sh pack` | 校验完成状态，打包可回传文件，不联网 |

默认输出为 `runs/temporal_v1/`，可在第一条命令之前指定独立的绝对路径 `FHT_OUT`。每个输出目录由一个主进程持锁，实际结果写入验证、正式、复核三个子目录。验证阶段的四个有效长度只在独立进程内处理；正式阶段沿用原有编码方式。

## 复查窗口和测试

```bash
python protocol.py /tmp/temporal_reference
diff -r frozen /tmp/temporal_reference
python test_temporal.py -v
python test_report.py -v
```

两个测试脚本使用 NumPy、E5.1 的 `lib/`、`tests/` 和 `code_cf/`。在非默认布局下需设置 `LL_ROOT`。测试中构造的重试数据只用于验证计分，临时目录自动清理。另有 `check_encoders.py`，在配置好训练机 PYTHONPATH 后，用项目的 HistoryPolicy 接口与小尺寸 Flax Perceiver 检查四种有效长度及原始路径恢复，使用合成输入，不加载真实权重。上述检查已纳入八卡入口。
