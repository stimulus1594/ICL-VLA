# B角色 Goal：gdmxb，独立复核＋种子43

指定机器：**t-20261213223816-gdmxb**，允许对应worker后缀。资源：8张H20，M0实测可用性。

**完整算法、对照、预算、统计和验收要求以[总任务书](../GOAL.md)为准。先完整阅读，再执行。** 本文件只明确本机职责。

## 1. 本机目录与写入范围

- 本机根：`/high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/gdmxb`
- 本机代码/日志/检查点/输出/缓存/PROGRESS.md都写在本机根下面。
- `../shared`、`../vfmwb`、`../report` 对B全部只读。
- 原PSR、CF、ICI、共享数据/模型/环境只读，不source它们的启动脚本，不安装共享包。
- 本机执行记录带UTC时间、主机名、PID/GPU与阶段；本文件不是执行记录。

## 2. 可以立即做的工作

先读总任务书，在本机完成M0：

1. 主机必须匹配gdmxb；记录8张H20、驱动、环境和现有GPU进程，不停止其他任务。
2. 自己clone指定openpi/layout依赖和原PSR提交，只在自己的目录改路径/缓存/启动接口。
3. 做渲染重复核对，排除本机不稳定的渲染GPU，不能直接照搬另一台名单。
4. 核对PSR冻结的query/K检索ID、库/阶段/统计量、模型hash及RD batch1输入。
5. 查看 `../shared/code_ready.json`。尚未发布时记录waiting_for_code，继续独立的环境和源数据检查；不要自行实现另一套多帧算法，不写shared或A代码。
6. 等待文件存在不等于接受：必须核对任务版本、commit、hash与全部测试状态。

## 3. 拿到公共实现后

1. 从A声明的本地代码仓库按冻结commit以 `--no-hardlinks` 克隆到本机code；配置本机PMV_RUN_ROOT。A源仓库只读，不在里面checkout或写git锁。
2. 独立复跑总任务书M1测试，尤其REP3实际帧相同但名义offset为[0,12,24]、四变体同形同初始化、动作/状态/K ID不变、末尾clip、空槽mask与训练/推理一致性。
3. 若有问题，写 `outputs/issues/<id>.json`：问题、复现输入、源hash、日志和需要的公共修复；不私改算法后继续当作相同实验。
4. 四变体各做200步测速，写 `outputs/benchmark.json`，包括测试/版本、s/步、显存、I/O和编译开销，供A制定共同计划。
5. 等待 `../shared/frozen_plan.json`，核对本机benchmark被纳入、共同S/LR/矩阵和本机资源准确，写本机 `outputs/m2/plan_ack.json`。
6. 没有有效计划或hash不符，不开始正式训练；无需等A同种子训练结束。

## 4. seed43训练和评测

本机所有正式训练使用seed43，四变体的query/噪声/目标/初始化逐项匹配：

| 本机轮次 | GPU0—3 | GPU4—7 |
|---|---|---|
| 第1轮 | F1 | REP3 |
| 第2轮 | VID3 | VID8 |

- S、batch32、4卡FSDP、LR与优化器由共同冻结计划确定，四模型不能单独改预算。
- 保留中点与最终检查点；只用最终步做正式评测，不根据验证或最终留出挑模型。
- 本机工程val160次、主留出2800次、训练抽查800次、历史G seed43本机复核700次：共4300次正式执行＋160val。
- 历史G仍用原全局输入/旧检查点，只通过本机兼容入口评测，输出写B目录。
- RD端口8300+GPU，只监听127.0.0.1；查询batch1，每5步刷新。
- 训练期间不在训练GPU上评测；进程/服务/监控只由本机启动和清理。
- A执行seed42的L10等次要诊断，本机无需复制这些诊断，也不为追分添加新条件。

## 5. 本机交付，保证A能可靠汇总

完成后输出：

- `outputs/report/REPORT.md`、`REPORT_inline.md`、seed43的numbers与checks；
- `outputs/delivery.json`，原子发布，包含主机/seed、公共code_ready与frozen_plan的hash、代码commit、S、参数/数据hash、训练日志和检查点清单、每组cell清单、实际试验数、缺失/额外/重复条目、源文件hash和未做项目；
- `PROGRESS.md`：真实完成/等待/异常、补跑与服务退出状态。

只有必要训练/主测试/抽查/旧G复核/检查齐全且配置匹配，才写complete。阶段名、文件路径、init_offset和num_trials都是结果键的一部分；工程val不能误当正式抽查。

本机低分不是停止条件，保持预定4个变体和统计；不能砍掉REP3或F1只交付VID8。无效结果写failed/partial并附证据，不给A一份貌似完整的结果。

## 6. 本机启动指令

```text
/goal 按 /high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/GOAL.md 和 /high_perf_store3/users/fuhu/zero-wam/pi05_micro_video/gdmxb/GOAL.md，在 t-20261213223816-gdmxb 执行B角色：先完成本机环境与源数据核对，按shared/code_ready.json克隆A冻结实现并独立测试/测速，ack共同计划后训练评测seed43的F1/REP3/VID3/VID8；完成本机图文、checks和原子delivery，供A合并。只写B目录，不修改A/shared/report及原PSR。
```

