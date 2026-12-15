# M0–M5 完成验收

验收对应 main 提交 `f35d46b410d241357a41becfcf696d9785f48fb3` 的 GOAL.md。运行版本 `448c3ce336835d5cee28`，正式输出为本目录，未更换实验范围。

| 要求 | 当前证据与范围 | 结果 |
|---|---|---|
| M0 获取完整目录、保留旧工作区 | 新目录14源文件Git blob/SHA-256校验；SOURCE.json；旧HEAD71cde6ad保持不变，无全仓覆盖更新 | 通过 |
| 核对正确上一轮代码和results8_verified | 上轮58项产物指纹、冻结reference和planned_windows复算逐字节一致；未使用results8失败预检 | 通过 |
| 主机、设备、空间、路径及输入来源记录 | 任务根目录PROGRESS.md、run_environment.json、device_mapping.json、inputs_before.json、plan.log | 通过 |
| 冻结e51_h 9999，无训练、无旧代码或权重写入 | 输入159项前后SHA-256/大小/mtime一致；检查点57和旧轮84文件集合不变；原14文件及旧Git已跟踪文件无差异 | 通过 |
| M1单主进程、八槽位固定调度 | launch.json、driver.log；18验证组合、6正式+2复核；未使用torchrun/DDP；PID3191978及26工作进程均已结束 | 通过 |
| 当前物理设备识别及正确EGL映射 | 实时UUID、PCI、EGL render node与上轮完全一致后复用；CUDA槽0–7/EGL6,2,7,3,2,3,0,1；避开4、5 | 通过 |
| 测试、编码器和八卡预检 | 9协议测试、2计分测试、四长度真实HistoryPolicy/Flax检查；8路JAX恰见1张H20且两路参考像素和17989059/18617173 | 通过 |
| M2验证样本隔离与完整十组 | val目录18份JSON、90查询条件/30任务初态，35首败、350重试；初态30–34、绝对角25/28/31，无训练0–29或正式35–49混入 | 通过 |
| 真实有效长度掩码及原路径不变 | CPU测试验证softmax前屏蔽与移除K/V行等价；原128步路径恢复；M/A相机及原始索引一致，M向量恰为0…L−1，保留128位置表代表槽 | 通过 |
| 验证格式处理只在内存、正式重新载入原模型 | 原worker.py仅phase=val替换位置选择；26个组合独立新进程；正式无M分支、文件源码未改 | 通过 |
| 验证总体与分角度成组分析，不据成绩改正式条件 | val/pairs.csv、metrics.json、by_angle.csv；按任务内初态三角度一起bootstrap5000次；正式方案原样运行 | 通过 |
| M3正式六任务初态35–49，唯一共同首试 | 6份test JSON各15初态，90唯一组合，13首试成功/F77；成功无重试 | 通过 |
| empty、A1–A6、B1–B4、B2缺省规则 | 规范窗口逐条校验；C70，七个无闭爪事件初态仅缺B2，其他十组保留；840重试/930策略执行 | 通过 |
| 同场景、同噪声、真实偏差、无历史标签泄露 | 源trial及slice_history保持不变；全部重试seed、scene、reset RNG、eef起点、L2角度、context长度通过verify | 通过 |
| 首次闭爪事件和固定随机窗口 | 90条事件元数据、77个B2/B4窗口起点与冻结预演相同；B4含事件8、与B2相交16、完全相同0；未重抽 | 通过 |
| 保存实际原始/相机/向量索引与首五步命令 | 每份原始JSON的window及first5_cmd_xy；trials.csv；sampling_audit.csv；四类源张量SHA-256齐全 | 通过 |
| M4上轮轨迹复现、不拼接旧数据 | 90首试加empty/A1/A6各77，共321摘要匹配；test/checks.csv无差异；本轮自身配对计分 | 通过 |
| 三主比较成功数、独有成功、精确McNemar和Holm | test/pairs.csv/metrics.json及CONCLUSION：A4−A1 Holm0.00293，B2−B4 0.62906，B3−A1 0.00515；分母77/70/77 | 通过 |
| 5000次任务内初态配对区间及分任务结果 | 原analyze.py不变、15项统计复算逐字节一致；test/pairs.csv/图表；验证初态跨角度整组抽样 | 通过 |
| B2共同分母、探索性全部保留 | B2对B4使用12/70对9/70；14探索性总体及逐任务统计、原分子分母/未校正p齐全 | 通过 |
| 方向及近零排除 | test/by_task.csv、trials.csv、mechanism_audit.csv；全部条件近零排除0；正式/验证/复核最小重试终止步70/66/80，前五条命令确实执行 | 通过 |
| 四条跨卡完整复核，含正负符号及家具重置 | replicas.json四项ok=true；轨迹、源图像/状态/动作哈希、采样及首五步命令一致；另验分支顺序相同；独立48次策略执行不并主表 | 通过 |
| M5全部指定原始及统计产物 | 18验证/6正式/2复核JSON、launch/status/logs/replicas/report；两阶段trials/checks/by_task/pairs/metrics/report及val/by_angle均完整 | 通过 |
| 中文图文报告与来源明确的三类以上图表 | CONCLUSION.md含214行，四类PNG/PDF/SVG图，逐项计数/区间/首败选择、阶段/事件/格式解释和局限齐全 | 通过 |
| 重训决策、禁止不当结论或额外训练 | 优先独立验证稀疏覆盖，不直接重训；闭爪命令未当作成功抓取，未声称已见任务的跨任务泛化；未增加训练/角度/任务 | 通过 |
| 结果打包及清单排除规则 | 按原pack.py执行；ZIP57成员含26原始JSON和SHA256SUMS；无缓存、日志、PID或权重；首次生成未覆盖旧包 | 通过 |
| 回传包完整性、版本及真实数据数量 | bundle_audit.json：CRC、56项SHA-256、与本地字节、报告相对链接全通过；查询90/90/4；包4,587,739字节 | 通过 |
| 耗时、故障、最终状态和未解决项 | timing.json、PROGRESS.md及CONCLUSION；主进程59分48.4秒，无工程故障/重启，stage=complete，所有模型进程已退出，无未解决工程问题 | 通过 |

包 SHA-256：`049da1656a942a8fbc50baa0a696e17ae74ea9ece20f497ec57306db9df49d0c`。

机器可读总验收见 COMPLETION_AUDIT.json，科学推断范围和未证实问题保留在CONCLUSION.md中。原始日志、输入不变性证据与补充稽核表保留于本机；回传包遵循GOAL.md指定的精简清单。
