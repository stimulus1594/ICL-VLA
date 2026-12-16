# E51-H 机制实验结果（2026-12-16）

本目录发布四个角色的最终离线结果包。压缩包通过 Git LFS 保存；每个包旁边的 `.sha256` 文件可用于校验。包内包含结果表、审计记录、复现代码和必要的小型图表，不包含模型权重、训练数据、凭据或宿主机私有路径。

## 结果概览

| 角色 | 主要结果 | 结果包 |
| --- | --- | --- |
| A | 最后层 Value 方向准确率 **80.56%**（145/180），MAE **25.30°**；支持方向可读性，不证明策略使用该信息。 | [`A_results.zip`](A/A_results.zip) · [`结论`](A/delivery/CONCLUSION.md) |
| B | R 历史响应方向增益 **0.0947946**，95% CI `[0.0772973, 0.113057]`；U 命令重标增益约 **5.77e-05**，CI 包含 0。 | [`B_results.zip`](B/B_results.zip) · [`结论`](B/delivery/CONCLUSION.md) |
| C | `cross_same − cross_flip` 为 **+47.7273 pp**，95% CI `[40.625, 54.9618]`；`cross_same − empty` 为 **+32.5758 pp**，95% CI `[24.2641, 40.9842]`。 | [`C_results.zip`](C/C_results.zip) · [`结论`](C/delivery/CONCLUSION.md) |
| D | `plus − own` 为 **+25.00 pp**，95% CI `[17.56, 32.80]`；`minus − own` 为 **−37.8788 pp**，95% CI `[-45.74, -29.71]`，两项 Holm 校正 `p=0.000040`。 | [`D_results.zip`](D/D_results.zip) · [`结论`](D/delivery/D_results/report/CONCLUSION.md) |

A、C 为角色级结果，报告中的 `complete_family=false` 表示未将所有预设角色合并为一个全家族检验。所有结论仅适用于报告所述冻结检查点、任务、初态和实验协议；不能据此宣称跨模型、真机或泛化性能提升。

## SHA-256

```text
ea4a86972efdea37af68b190c2bb1a96031842e0bfcf09e59063f267fc37c749  A/A_results.zip
3b752c67a5c472244628df3e090fd7f82182bc0affd89b6efcb422ab4118e62f  B/B_results.zip
6d6bd92f685be0932dd42268f87b95ba802040bbf6a3b4630d346302b9a7b3d8  C/C_results.zip
b1f1726cf48911cd0a334669764aee12dfae71ea8dc25337f77935a4fcfb6d38  D/D_results.zip
```

克隆后运行 `git lfs install` 和 `git lfs pull` 获取压缩包；也可以在对应角色目录运行 `sha256sum -c <ROLE>_results.zip.sha256`。
