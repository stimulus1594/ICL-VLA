# M0–M5 逐项完成验收

本验收对应main提交`bf4bedbc0aed397ca36c2ee2251205fb17063cf4`的GOAL.md。运行版本`d8c401d6acf1d45974b4`，完整主实验范围保留为13条件、六任务90初态和四个独立跨卡复核初态。

| 要求 | 本轮直接证据 | 结果 |
|---|---|---|
| M0 获取新switch目录及固定main版本 | SOURCE.json列12源文件Git blob/SHA-256，全部逐文件匹配；仅提取新子目录，旧HEAD324d0c7f未切换 | 通过 |
| 正确复用旧45代码与temporal参考 | 上轮45的58项产物指纹通过；reference_recount.json由temporal六正式JSON重建，与reference.json逐字节一致 | 通过 |
| 只读冻结e51_h 9999，不训练、不改旧实验 | inputs_before.json/inputs_unchanged.json对435文件的集合、内容、大小、mtime前后核对，57检查点、84旧45、136旧temporal文件均不变；旧Git已跟踪无diff | 通过 |
| 环境、路径、缓存、主机、磁盘、命令留档 | 根目录PROGRESS.md、run_environment.json、plan.log、launch_switch.sh；缓存仅独立输出.cache，未改原环境 | 通过 |
| M1一个主进程，不用DDP/torchrun | driver.log、launch.json、driver.pid和真实/proc句柄；主PID3481578，8工作进程独立槽位，均已退出 | 通过 |
| 当前物理卡识别后复用映射 | 实时UUID/PCI及EGL render node核对；八CUDA不同UUID，EGL6,2,7,3,2,3,0,1，仅物理集合一致才复用 | 通过 |
| CPU集成、模态掩码、路径、八卡渲染预检 | 10项test_switch全部通过；check_masks通过；8探针各1JAX H20、未打补丁双相机参考和17989059/18617173；正式colorspace_linear | 通过 |
| M2六任务初态35–49且首试共用 | 6主JSON各15唯一初态，总90；空历史首试成功13、失败77；成功无重试，失败均13条件 | 通过 |
| seed7、等待10步、重规划5步、奇偶±45°、原指令/判据 | 原方案和旧源码指纹不变；所有任务元数据、L2角、环境RNG和重试种子通过verify；first与旧存档一致 | 通过 |
| F/P来自同一在线首败、P覆盖全程25点 | worker.build_inputs、grids和check_masks保持原样；实际grids逐初态验证，源top/wrist/state/actions哈希匹配旧首败；未使用旧动作代替推理 | 通过 |
| 第6次规划前切换，不额外推理/重置/重播 | 原SwitchPolicy每次调用只设缓存；cache_path逐条符合0–24与25后模式；num_inferences=ceil(executed/5)，无额外调用 | 通过 |
| 前25条7维命令、状态哈希、EEF及前6次双相机/本体输入一致 | 原worker逐首败断言+details.py独立读表，pre_switch_audit.csv共154对全部精确；第6次输入相同输出允许变 | 通过 |
| 提前结束公平处理与完整主样本 | 实际0/154对提前结束，各条件至少执行71命令；全部77首败纳入，没有挑上轮不一致11场景 | 通过 |
| M3六模态子集的正确历史token掩码 | V64、Q32、U32、VQ96、VU96、QU64；压缩后历史Transformer前掩码；make_caches对实际128格mask逐组断言，不是原输入置零或混合后掩码 | 通过 |
| 缺失模态扰动不影响有效输出 | 原check_masks使用HistoryPolicy/模型mask/cache路径检查六子集，被屏蔽模态扰动后有效输出一致，F/P和全1mask路径恢复一致 | 通过 |
| X1/X2只改变各自采样通道且Q/U一起 | 原build_inputs与check_masks逐数组对照；X1图F/向量P，X2图P/向量F，历史模态全保留，时间错位限制在报告注明 | 通过 |
| 不改当前图像/状态/语言，不读分支标签 | 原SwitchPolicy只更换第一次失败缓存，infer当前输入透传；build_inputs不含角度/任务标签/结果；每分支独立场景和统一噪声 | 通过 |
| M4实际计数90+13F₀，复核单列 | checks90、queries77、13条件各77，1001重试、1091策略；复核4首试/52重试/56策略，共1147策略，独立不并主表 | 通过 |
| empty/S1/S2及首败源输入复现 | archive_comparison.csv 321项全部相同，77份四类源历史哈希匹配；test/checks.csv 90/90无漂移，无回填 | 通过 |
| 只有两主检验，双方成功/独有成功/分母、精确p、Holm和区间 | metrics/pairs及CONCLUSION：S3−S2 24/19、8/3、+6.494pp、Holm0.2265625；S1−S4 28/20、8/0、+10.390pp、Holm0.015625；各n77，区间[-1.3,14.3]/[3.9,16.9] | 通过 |
| 保留六任务结构，5000配对bootstrap，区间不多重校正 | 原summary.sensitivity完整输入逐首败重算，seed4512、5000次任务内初态配对；details再次核对核心区间，报告注明范围 | 通过 |
| 早期比较及模态/交叉为探索性，按任务拆分 | test/pairs.csv含20比较×7任务汇总=140行，18额外比较未改为主项；分任务完整13条件表与源表全部保留 | 通过 |
| 分开解释切回恢复和切走损失 | CONCLUSION明确S1−S4有信号、S3−S2未显著，不宣称等效、不认定全部由早期差异造成 | 通过 |
| 切换后5步角差及25/30/40/50/60/70步EEF差，有效分母与零差 | paired_traces154、trace_stats14；两对角度与每步均n77，近零排除0，第25步全0；位置差定义为分离而非任务误差 | 通过 |
| 四跨卡全字段核对，包含正负角与家具 | replicas.json四项ok=true；独立检查different_cuda与fingerprint全部一致，包括order、source、轨迹、commands、cache_path、query/state哈希 | 通过 |
| 完整报表重算，不启动模型 | bash run.sh score成功，9核心文件逐字节相同；pack再重算也相同，记录score.log/score_rebuild.json | 通过 |
| M5全部指定原始记录与统计/日志 | launch/status、6test+2replica JSON、replicas、日志齐全；test/report/metrics/by_task/queries/pairs/checks/paired_traces/trace_stats全部非空完整 | 通过 |
| 中文报告回答三问，图表带出处和局限 | CONCLUSION225行、五组PNG/PDF/SVG15图，已目视核对；含分子分母、区间、模态错位/掩码分布偏移和单检查点已见任务限制 | 通过 |
| 保留负结果、报告复现差异/故障/耗时/下一步 | 13条件全部保留，0复现差异、无工程故障/重启；31.3s预检、46m25.7s评测/计分、总46m56.9s；建议阶段读取独立验证，无追加训练 | 通过 |
| 按原pack产生回传包、不覆盖旧包 | 首次switch_test_results.zip 35有效载荷+SHA256SUMS=36成员；原版finish.py打包，没有同名包被覆盖 | 通过 |
| 包含原始/统计/结论/图，排除缓存权重PID完整日志 | audit_delivery.py验证精确清单、8原始JSON的90/4查询、报告相对链接；无排除类文件 | 通过 |
| ZIP完整性和版本，最终无存活实验/未解决问题 | CRC/SHA-256/与本地字节全部通过；stage complete，8参考渲染精确，主及8工作PID均消失，COMPLETION_AUDIT.json记录无工程遗留 | 通过 |

结果包：`switch_test_results.zip`，6,890,297字节。

SHA-256：`5eb5de7ea1b53b760bc4ff44fbe421e7ac9cd8269790266b3b9bd502fa9cffba`。

完整日志和输入指纹留在本机；回传包遵循GOAL.md指定清单。没有运行可选mirror，也没有自动发布结果。
