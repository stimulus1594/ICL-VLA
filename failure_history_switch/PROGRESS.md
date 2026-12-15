# Failure History Switch · M0–M5 进度

## 2026-12-15 · M0 只读输入与隔离

- 新目录：`/high_perf_store3/users/fuhu/zero-wam/failure_history_switch`；独立输出：`runs/switch_v1/`。本轮新增文件仅写在该任务目录和独立输出中。
- 从 GitHub main 提交 `bf4bedbc0aed397ca36c2ee2251205fb17063cf4` 仅提取本子目录，12 个源文件均与 Git blob SHA-1/SHA-256 校验一致，详见 SOURCE.json。原工作区 HEAD 保持 `324d0c7f`，未覆盖更新旧实验。
- 已阅读 GOAL.md、README、协议、工作进程、启动器、掩码测试、计分、打包及测试实现。完整执行13条件、两个主检验、四条跨卡复核；不运行可选 mirror，不追加训练或其他实验，不自动发布。
- 复用相邻 failure_history_45 的环境与运行器；上轮58项产物指纹通过 ARTIFACTS.sha256 校验。冻结参考来自 failure_history_temporal/runs/temporal_v1 的六份正式JSON，需重建 reference.json 并比较。
- 主机 `t-20261213223828-vfmwb-worker-0`，8张H20均无实验作业；GPU5有18MiB基础占用，其余约3MiB，未操作其他作业。磁盘工作卷可用约2.6PiB，/tmp可用约1.5TiB。
- 权重只读使用 `latent_e51/ll/outputs/checkpoints/e51_h/run/9999/params`，Python为 `conda_envs/openpi`，共享资源为 `/high_perf_store3/evad-autolabeling/fuhu/shared`。
- 执行前后记录检查点、旧实验文件、运行源码、分词器和数据索引的文件集合、大小、mtime及SHA-256。实际设备集合匹配后才复用上轮CUDA UUID/EGL映射，并重新探测PCI对应和八路参考渲染。

## 执行与验收顺序

1. M0：核对reference、设备、资源和输入指纹；记录计划。
2. M1：唯一后台主进程执行 `bash run.sh h20`，通过CPU集成测试、历史掩码路径、模型路径及8路JAX/EGL预检。
3. M2–M3：6正式任务初态35–49、2复核任务初态35/36。13条件：empty、S1–S4、V/Q/U/VQ/VU/QU、X1/X2。每个首败共享首次失败、场景和第二次噪声；第6次规划前切缓存，不重置或增加推理。
4. M4：90唯一主初态、实际F0、90+13F0执行；S3/S2及S1/S4前25步命令/状态/轨迹、前6个输入哈希完全一致。两项主检验精确McNemar、Holm、5000次任务内配对bootstrap；其余探索性。核对轨迹分离及各自有效分母，四项跨卡完全复核。
5. M5：重新计分、中文图文报告及三类图表、只读输入复核、`bash run.sh pack`，逐成员验证ZIP清单和SHA-256。全部负结果保留。

启动脚本为launch_switch.sh；主日志driver.log、PID、阶段和逐任务日志写入独立输出。代码/设备/主机改变须换新输出并留档；仅配置不变的中断任务按原顺序恢复。

## 12:06–12:07 UTC · M0完成，M1预检通过

- reference.json已从同机上轮6份正式JSON重建到reference_recount.json，逐字节一致，确认90首试、77首败，empty/S1/S2上轮成功6/28/19和源历史哈希。
- 12:06:39 UTC完成输入指纹：57检查点、84旧45文件、136旧temporal文件、76评测源码、68OpenPI源码、6颜色模块、4模型输入、4共享元数据，共435文件。记录文件集合、字节数、mtime_ns及SHA-256，见inputs_before.json。
- 实时CUDA UUID/PCI与EGL render node/PCI已核对，见run_environment.json；同物理卡集合匹配后自动采用EGL6,2,7,3,2,3,0,1，8张卡均承担独立策略推理，部分渲染跨卡、EGL2/3各两路。
- 唯一主进程PID3481578。10项CPU集成测试全部通过（4.067秒），覆盖真实旧运行器、切换第6次调用、首试和分支随机流、预切换不一致拒绝、并行隔离、报告/打包/复核、Holm。测试中的mirror仅为合成规则检查，没有启动可选真实mirror实验。
- 历史掩码CPU检查全部通过：原始F/P缓存恢复一致，X1/X2只切换各自采样通道；缺失模态扰动不影响有效历史输出；rank-2掩码在历史自注意力前生效，缓存不消耗动作随机数。
- 模型路径与colorspace补丁预检通过；8路JAX每进程恰见1张H20，EGL参考双相机像素和均17989059/18617173，全部exit0。
- 6正式工作进程3488703–3488708和2复核3488709、3488710已启动，阶段test。原始12个方案文件未改，本轮未发现工程异常。monitor.py读取具体PID内核状态和日志，追加observations.jsonl，不依赖锁文件判断进程。

## 12:14 UTC · M2–M3 持续运行与复核落盘

- 两个复核进程均正常结束，test仍由6个正式工作进程运行。复核4个初态均有13条件，`analyze.verify`逐条验收通过，包含两对前25步命令、仿真状态哈希、末端轨迹及前6次规划输入哈希精确一致。
- 复核的4个首试及12个empty/S1/S2轨迹摘要全部与旧参考相同，四份源历史state/actions/top/wrist哈希也完全相同。真正跨卡比对待对应主任务落盘后再由主进程与独立稽核进行，暂不把已落盘等同于复核全部完成。
- 主样本已完成13/90初态，当前无工程错误或参数变更。原始12文件指纹未改，运行版本为`d8c401d6acf1d45974b4`。
- 新增details.py和plot_results.py仅用于完成后读取原始JSON/CSV做稽核和图表，不进入策略推理或改变13条件。

## 12:53:51 UTC · M2–M3 全部完成

- 主进程stage=complete，6个正式任务各15初态、2个复核任务各2初态全部正常退出；具体PID由driver.log与内核/proc核对。未重启、未换版本、未调整13条件。
- 实际主样本90唯一初态，首试13/90成功、F₀=77；13条件各77重试，共1001重试、1091正式策略执行。复核4初态、52重试、56策略执行另计，总真实策略执行1147次。
- 原始154对主切换前检查全部精确一致：两对S3/S2、S1/S4的前25条7维命令、状态哈希、末端路径前26点及前6次双相机/本体输入哈希一致；第6次输出允许不同。0对切换前提前结束，全部保留在主检验。
- 4/4跨卡复核精确一致，涵盖正负角度和家具重置。比对源历史四类哈希、分支顺序、轨迹摘要、记录命令、缓存调度、状态及查询哈希，不并入主表。
- 与旧参考的321个可比轨迹摘要和77份首败源历史哈希完全一致，90/90查询无复现差异。未从旧结果回填。
- 13条件成功数（各/77）：empty6、S1=28、S2=19、S3=24、S4=20、X1=25、X2=22、V=2、Q=7、U=12、VQ=8、VU=18、QU=25。

## 12:54–12:56 UTC · M4 计分、输入复核、图表与中文报告

- 两项主检验S3−S2：24/77对19/77，仅左8/仅右3，差+6.494个百分点，精确双侧p=0.2265625、Holm同值，5000次任务内配对bootstrap区间[-1.3,+14.3]；S1−S4：28/77对20/77，8/0，差+10.390个百分点，原始p=0.0078125、Holm0.015625，区间[3.9,16.9]。区间本身不多重校正。
- 所有20项总体及分任务配对保留；其余18项是探索性，原分母、双方独有成功数、原始p及区间均齐全。结论区分“切走F会损失”和“切回F恢复未显著”，不把不显著当等效。
- 切换后指令角差中位数S3/S2=0.36166°、S1/S4=0.47868°；实际25步末端差均0，70步差中位数4.962439mm、3.921288mm。各距离和角度分母均77，近零排除0。正式各分支至少执行71条命令；逐条核对executed=steps+success，未混淆零基旧steps与真实执行数。
- details.py独立读取全体原始记录，核对全部源文件、真实模型代码指纹、检查点、13条件、索引、随机种子、前缀、分子分母、精确p、Holm、区间、轨迹指标和真正不同CUDA卡上的完整复核，通过。产物diagnostics.json、pre_switch_audit.csv、archive_comparison.csv、trace_audit.csv；原始统计CSV行数checks90、queries77、by_task91、pairs140、paired_traces154、trace_stats14。
- `bash run.sh score`复算，replicas.json及8项test核心表格/报告共9文件逐字节一致，见score.log和score_rebuild.json。打包命令也再次复算，未更改核心统计。
- 12:54:54 UTC完成运行后输入复核，435输入的文件集合、内容SHA-256、大小、mtime均与运行前完全相同；原12实验文件仍与main提交bf4bedbc逐文件相同，旧Git已跟踪文件无差异。
- 五组图（switch_success、switch_pairs、modality_ablation、cross_sampling、post_switch_traces）全部导出PNG/PDF/SVG，嵌入数据来源，经过目视核验。误差线与IQR带含义分开，轨迹图展示有效分母。
- 中文CONCLUSION.md已完成，回答三个问题，含13条件、两主检验、18探索性检验、分任务表、轨迹分离、模态/采样错位和掩码分布偏移限制、设备映射及下一步判断。移除U损失点估计最大；QU接近完整但未判等效；采样交叉仅作探索性。先独立验证按阶段读取，不追加训练。

## M5 本地打包与完成验收

- 执行原版 `bash run.sh pack` 生成 `runs/switch_v1/switch_test_results.zip`，首次生成，无同名旧包被覆盖。包含35项有效载荷和SHA256SUMS共36成员：8原始任务JSON、launch/status/replicas、完整test统计、中文结论和15图文件；排除缓存、模型、PID和完整日志。
- audit_delivery.py逐成员核对ZIP CRC、SHA256SUMS覆盖、与本地文件逐字节一致、相对链接、13条件和90/4查询计数、8路参考渲染以及所有进程已退出，通过。最终机器记录为COMPLETION_AUDIT.json，逐项要求对应证据见AUDIT.md。
- 包大小6,890,297字节，SHA-256：`5eb5de7ea1b53b760bc4ff44fbe421e7ac9cd8269790266b3b9bd502fa9cffba`，校验侧文件switch_test_results.zip.sha256。
- 有效轮启动12:06:55 UTC，正式阶段12:07:26.292035 UTC，完成12:53:51.943156 UTC；主进程用时46分56.9秒，含31.3秒预检和46分25.7秒正式评测/自动计分。图文/打包后处理另行留档。本轮无工程异常、重启或未解决问题。
- 交付目录：`/high_perf_store3/users/fuhu/zero-wam/failure_history_switch/runs/switch_v1`。CONCLUSION.md、switch_test_results.zip及所有原始日志和额外稽核文件均保留本机。未自动发布，不运行mirror、不追加训练，旧实验和模型权重保持不变。
