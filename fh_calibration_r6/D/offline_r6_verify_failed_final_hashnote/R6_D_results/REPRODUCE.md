# R6 D 离线复算

解压到 R6_D_results/ 后，CPU 环境执行：

```bash
export CUDA_VISIBLE_DEVICES=
export JAX_PLATFORMS=cpu
python3 verify_files.py
python3 audit6.py .
python3 report6.py .
```

`audit6.py` 直接读取 540 条 test 和 24 条 replica 原始 JSON，逐条件核对 reset、终止、分支和 sham，独立计算 adaptive−plus / adaptive−own，复核 ±37° anchor，并统计 telemetry。`report6.py` 重建中文报告与 PNG/SVG 图。原始模型推理、权重和 GPU 不在包内，离线复算不加载它们。计时 sidecar 明确包含观察器开销，嵌套事件不得相加。
