# JV-1222 A 最终工程报告

本轮从完整 `vid_a_robot/s42/19999` 起点构造一棵联合参数树。8 卡 FSDP 训练 1,000 步，B 的人手/机器人 RGB paired action-flow、C 的阶段辅助标签和 D 的失败 history angle 监督在同一 loss 中求导。step 999 的 flow loss 为 0.408648，D angle loss 为 0.001507，梯度范数为 3.296888；step-1000 Orbax 保存完成且无异步错误。

最终推理包是 `A/snap/candidate-final1/`，树 SHA256 为 `a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`。它只含一棵完整 `params` 树和推理源码，不依赖旧 base checkpoint。独立 8 GPU 与单 GPU 冷启动都输出 finite 的 `[1,50,32]` 动作；真实 B 人手/机器人输入、AUTO、序号选择和 D history 路径 endpoint smoke 输出 finite 的 `[4,50,32]`。

当前合约指纹为 `9a3ef47f306fa05428e6bdbd2e9df97f186338db3db6ab655c3d988db7fec1a0`。`candidate-final1`、`interface-r4`、`pairs-r2`、`labels-r3` 和 `retries-r2` 标记均已在当前源码下 verify。旧 contract 标记保留作历史记录，不能作为当前依赖入口。

D 的 E51 retry target 没有与 B converted target 可证明相同的 scene key，因此训练只使用真实失败 history 和 angle supervision，未把 approximate target 当作动作目标。B/C/D 的正式闭环能力报告和录像仍由独立节点完成；本包中的 endpoint smoke 是工程路径证据，不是闭环成功率声明。

详细指标、哈希、冷启动和已知限制见 `A/audit/final_status.json`；证据集合为 `joint_1222_evidence.zip`。
