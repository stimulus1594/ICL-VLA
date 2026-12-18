# R6 D 故障与记录

- 初始工作目录是 zero-wam；本轮目标实际目录为 failure_history_calibration。按目标要求在该目录首先执行 `bash run.sh D plan`。
- 原版 pilot 与计时版 pilot 均完成，去掉 sec/seconds 后逐字段一致；计时版使用新 measured_v1 输出，未覆盖原版 run_v1。
- 外部 profiler 的 Python 回调会增加观察器开销；报告把 observer_selected_callback_seconds、模型前向、缓存、仿真 step 和整次尝试分开，禁止把嵌套项直接相加。XLA compile 日志按冷启动记录。
- Matplotlib 当前 DejaVu Sans 缺少中文 glyph，图中中文标题会出现缺字警告；数据、英文轴标签、SVG/PNG 文件和中文 Markdown 正文完整保留，不改实验结果。
- 监控中一次 GPU 查询命令使用了不存在的临时 cwd，命令未执行，正式作业与文件没有影响；后续用有效目录继续监控。
- 部分 worker 完成后进入 zombie 状态，父调度器仍存活并完成所有 90/4 文件；没有将异常或缺失填作失败。

正式日志无 Traceback、RuntimeError 或 ValueError。冻结输入、源码、tokenizer、norm_stats 和 EGL 参考均复检通过。
