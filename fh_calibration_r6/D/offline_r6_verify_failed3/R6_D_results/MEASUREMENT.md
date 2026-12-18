# 第六轮 D 成本观测说明

发布代码 protocol/engine/run/statistics6 保持原样，协议 c33cfdc42caa49e62786b2007862345937ce45f3a35e2751accaf0b31bd34953。未重写version函数或绕过任何校验，源快照与独立哈希保留。

D/telemetry_entry.py 通过 Python profile 事件记录原始 infer、_set_context、run_attempt、仿真L2 step、建模、创建环境、check_row、collect 墙钟；子worker用同一原版run.py执行。_set_context 返回时调用jax.block_until_ready以把缓存构建完成的等待计入缓存而不延迟到下一推理。仅同步，不改数组、条件、输出或随机数。JAX_LOG_COMPILES保留编译时间原始日志。实际原始sec仍由发布engine保存。

外部观察器有额外Python调用开销；选中回调开销另计，拒绝事件开销不在该数字中，故所有性能结论为本机此观察条件下的实测，不能宣称原始无观察器的绝对延迟。缓存、仿真、模型调用与整次尝试是嵌套项，不盲目求和。编译并非GPU推理，冷/热分别报告。

原版run_v1只进行无观察器pilot工程预检；正式采用全新 measured_v1/D/run_v1，重新plan/check8/pilot，再h20。原始方案和调用顺序遵照总任务书（H后E），不改方法和主终点。24跨卡副本逐字段比较时排除原版sec/seconds；sidecar纯实测时间不参与确定性比较。180条37度anchor及A/D公共摘要用于独立复现检查。八项Holm留给分发端，D本地不伪造其他角色结果。
