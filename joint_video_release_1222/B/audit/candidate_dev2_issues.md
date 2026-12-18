# candidate-dev2 B 复现问题

1. 单卡 Orbax 恢复失败：保存的 sharding 要求 8 卡拓扑。
2. 8 卡加载通过，但 `UnifiedPolicy.inspect_demo()` 对 0-D `argmax` 做 `[0]` 索引，导致真实 smoke 的第一处接口异常。
3. B 局部兼容修复后进入环境，第二次动作查询触发 `runtime.history_inputs()`：candidate 内部 commands/states 长度不一致。统一接口没有提供动作发送后追加真实状态的回调。

这些问题均来自 dev2，未改写候选、未填成功率。候选最终发布前需由 A 修复并重新冷加载。
