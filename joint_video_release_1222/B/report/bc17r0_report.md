# B bc_1217 r0 独立验收

B 完成 40 个 development groups、120 个 correct/wrong/blank arms，完整保留录像、query arrays、scene/support/first SHA；所有 evaluator rows 无错误，但 120 条均未成功。严格划分修复清除了 72 个旧跨 split support 引用和 428 个未验证负例候选；strict same-scene pairs 为 0。alignment batch 有 16 个有效 anchors，paired alignment gradient norm 0.1035，candidate 未更新。该快照仍是 B r0，不能替代 r1 训练 loader，也没有改变 A 权重。

B r1 delivery archive `JV1222_B_bc1217_results_r0.zip` is available on the shared B workspace; archive SHA256 is `c4fbb5ad980b14f5c906057a6bbe38080c6bdb6626667a98b5f994dac212c07b`. Delivery verification marked all 19 requirements complete for the supplementary DEV scope.
