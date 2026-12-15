# A角色 Goal：vfmwb，公共实现＋种子42＋最终汇总

指定机器：**t-20261213223828-vfmwb**，允许对应worker后缀。资源：8张H20，M0实测可用性。

**完整算法、对照、预算、统计和验收要求以[总任务书](../GOAL.md)为准。先完整阅读，再执行。** 本文件只明确本机职责，不能用它替代总任务书。

## 1. 本机目录与写入范围

- 本机根：`/high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/vfmwb`
- 本机代码/日志/检查点/输出/缓存：都在本机根下面。
- 唯一公共发布目录：`/high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/shared`，仅A写。
- 最终合并报告：`/high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/report`，仅A写。
- B目录 `../gdmxb` 只读，不能写入B的PROGRESS、代码、结果或进程记录。
- 原 `pi05_stage_retrieval`、CF、ICI及共享模型/环境/数据全部只读。不调用原任务启动脚本。
- 本机执行记录写本机根的 `PROGRESS.md`，带UTC和主机名。本文件不是执行记录。

## 2. 按顺序完成

1. **M0**：核对指定主机、GPU进程/渲染/环境及原始输入hash；clone原PSR代码提交 `344406aee313ef874c495003cc7a060b5f9ff7a9` 到自己的code。
2. **M1**：实现4个变体F1/REP3/VID3/VID8，所有模型仍使用同一个冻结top3库和同一套状态/动作；增加同形25行图像时间表，按实际/名义offset区分输入。保持原参数初始化不受额外RNG消耗影响。
3. 完成总任务书全部必要测试和真实帧拼图后，冻结commit，原子发布 `shared/code_ready.json`；提供B可只读克隆的代码路径及复现命令。
4. A自己进行四变体200步测速；等待B的独立测试/测速。双方满足条件后，根据统一预算规则发布 `shared/frozen_plan.json`，核对双方本地ack。
5. **M3**：seed42正式训练：第1轮F1/REP3各4卡，第2轮VID3/VID8各4卡。同一seed、查询流、噪声、目标、batch、S和LR。
6. **M4**：工程val160次；主留出2800次；训练抽查800次；同seed历史G复核700次。主正式执行共4300次，本机仅使用渲染自检稳定的GPU。
7. 在主测试完整和预算允许时，依固定顺序做seed42次要诊断：L10（800）、support_only（800）、VID3重复/反序图片干预（800）、L0（800）。只能从末尾反向省略。
8. **M5**：完成本机检查/seed报告/原子 `outputs/delivery.json`；读取B的交付并核对算法、计划、S、参数和数据hash，然后生成双种子报告。M5必须在自动流水线里。
9. 停止自己的RD服务/监控进程，记录PID/退出情况，不触碰B或其他会话。

## 3. 公共文件契约

`shared/code_ready.json` 至少包含：

- 任务版本、发布时间、A主机；
- 原始PSR/openpi/layout commit与输入manifest hash；
- A代码路径、新commit、受跟踪算法文件的sha256；
- 4变体的actual offsets、nominal offsets、输入shape、公共参数shape；
- RD保持起始画面检索、策略每5步更新、oracle_stage版本；
- 必要测试及真实样例检查的路径/hash。

`shared/frozen_plan.json` 至少包含：

- code_ready hash、共同算法commit、双方benchmark hash；
- S、batch、LR/warmup、优化器、种子/机器对应、检查点策略；
- 每台可用渲染GPU列表、并发设置与端口；
- 主/val/次要矩阵、预计完成时间与预算降档依据；
- 主比较、统计族与次要诊断固定取舍顺序。

公共就绪文件用临时文件＋原子rename。冻结后不能原地改变内容却沿用同一hash/version。代码bug修复通过新版本清单明确作废和重跑范围；双方只更新自己的工作区。

## 4. 本机和合并交付

本机seed结果：`vfmwb/outputs/report/`；双种子报告：`../report/REPORT.md`、`REPORT_inline.md`、`numbers.json`、`checks.json`、`source_manifest.json`、`figures/`。

生成图表时使用标准科学绘图，并保留逐次配对统计、源文件和真实图片索引。不能用历史K代替本轮F1；不能仅看到VID3高于F1就断言时间信息有效，核心是VID3对REP3。

如果B尚未交付，先输出明确标“seed42中期”的本机结果及等待状态，不伪造双种子汇总。最终完成须两个交付检查通过，或按真实外部阻塞明确记录未完成项。

## 5. 本机启动指令

```text
/goal 按 /high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/GOAL.md 和 /high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/vfmwb/GOAL.md，在 t-20261213223828-vfmwb 执行A角色：公共实现与清单冻结、种子42四变体训练评测、次要诊断和最终双种子图文报告。只写A/shared/report，B和原项目只读；M5进入自动流水线，低分也完成预定对照。
```

