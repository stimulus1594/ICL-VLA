# A 接入本次 B 修复

此快照是训练数据与 loader 修复，不会自动改变旧 candidate-final1 的权重。

1. 按当前动态 contract verify 对应 exchange marker；使用 marker.relative，不猜旧路径。只读此目录。
2. 按角色命名导入 adapter.py（例如 b_bc17_adapter），open_dataset(ZW_ROOT, pairs.jsonl) 默认只允许 train；open_development_dataset 只供独立开发评测。两个 source reader 返回单个 uint8[16,224,224,3] RGB，不接受另一个支持视频参数。
3. collate.batch(ds, epoch, step, pairs=16) 返回 (arrays, metadata)。32 行排列固定 H0..H15,R0..R15。数组白名单见 fields.json。metadata 不得传入 actor；其中 semantic_group 只作对齐损失分组。
4. 对 arrays 的 top/wrist/state 调用原 CFTransform.current(..., "")；actions 调原 CFTransform.actions；obs 所有叶子 jnp.asarray。必须使用 arrays.step_mask，不得全真。C 若截断阶段边界，最终有效步为两个 mask 的交集。
5. 同一 batch 和 RNG 下，collate.train_loss(bridge, model, ..., mode="mix") 令 align 权重为 0；mode="paired" 保留 .10。两者都训练同一模型树，B 未训练任何新部署策略。
6. pmap 每卡必须拿到匹配的 local H 和 local R，再使用 gather_paired(h,r,axis_name) 全局收集后切半。全局 FSDP/JIT 分片可等价保证整批全局可见；禁止在只含一个来源的 shard 上直接切半。
7. 回归测试验证旧交错排列失败、同 target/step、真实尾部掩码、不同 epoch 查询时间、train 拒绝 dev、两组不同语义与全部标记。

原始 episode 映射以完整 actions SHA 校验 original manifest；机器人完整 top/wrist RGB 与逐帧 SHA 在 B 本机 audit 中。human 使用原 RGB 预提取的全部实际支持帧 SHA；没有读取人手动作、状态或跟踪。严格反事实对为 0；未验证困难负例已经移除。

开发 support 的 raw original demo 30..34 已排除，并对完整原始仿真状态与 benchmark 30..34 做 exact hash 不等检查；原始/benchmark 时间与状态约定不一致，没有伪造同编号映射。详见 dev_support.caveat。

A 在自己的新副本接入，不覆盖旧候选。B consumer_smoke 只能证明 A 环境可调用新 loader，不证明 A 已经采用新数据训练。
