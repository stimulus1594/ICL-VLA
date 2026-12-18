# JV-1222 A 最终工程报告

本轮从完整 `vid_a_robot/s42/19999` 起点构造一棵联合参数树。8 卡 FSDP 训练 1,000 步，B 的人手/机器人 RGB paired action-flow、C 的阶段辅助标签和 D 的失败 history angle 监督在同一 loss 中求导。step 999 的 flow loss 为 0.408648，D angle loss 为 0.001507，梯度范数为 3.296888；step-1000 Orbax 保存完成且无异步错误。

最终推理包是 `A/snap/candidate-final1/`，树 SHA256 为 `a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`。它只含一棵完整 `params` 树和推理源码，不依赖旧 base checkpoint。独立 8 GPU 与单 GPU 冷启动都输出 finite 的 `[1,50,32]` 动作；真实 B 人手/机器人输入、AUTO、序号选择和 D history 路径 endpoint smoke 输出 finite 的 `[4,50,32]`。

当前合约指纹为 `9a3ef47f306fa05428e6bdbd2e9df97f186338db3db6ab655c3d988db7fec1a0`。`candidate-final1`、`interface-r4`、`pairs-r2`、`labels-r3` 和 `retries-r2` 标记均已在当前源码下 verify。旧 contract 标记保留作历史记录，不能作为当前依赖入口。

D 的 E51 retry target 没有与 B converted target 可证明相同的 scene key，因此训练只使用真实失败 history 和 angle supervision，未把 approximate target 当作动作目标。随后用 task-local LIBERO 配置完成了 B 的 24 条 200-step task-limited replay（人手/机器人各 12 条，correct/wrong/blank，各 4 条，init20）、C 的 8 条真实视频读出和 D 的 4 条 history retry smoke；C candidate-final1 contract smoke 通过 AUTO、序号、非法请求和空 history 路径；C 的 280-arm capped replay 全部 finite、无 evaluator error；B 又独立完成了 bc17r0/r1 的 40 groups/120 arms/120 录像，所有 evaluator rows 无错误但 0 success，并由 A 复核 r1 recipient loader、tail mask、paired halves、dev protection 和 metadata exclusion。D 的 candidate-final1 formal capped replay 已完成全量 1,500 个 cell，所有首试和 retry arm 均在五步 cap 内失败。所有结果保留真实分母，不扩写成完整能力结论；本包中的 endpoint smoke、partial replay 和 capped replay 是工程证据，不是完整闭环成功率声明。

详细指标、哈希、冷启动和已知限制见 `A/audit/final_status.json`；证据集合为 `joint_1222_evidence.zip`。D 的 candidate-final1 capped formal replay 已完成 1,500 个唯一 cell（人手/机器人各 750，10 任务、15 初态、5 个角度），first/history/reset/mismatch 共 6,000 条五步轨迹均 finite、无 evaluator/schema 错误，成功数均为 0；独立复算见 `D/audit/d_formal_cap5_recount.json`。五步上限只能作为合同/状态证据，不能替代完整任务成功率；D E51 target 仍未与 B 建立 exact scene join。

已附两段真实 LIBERO 工程演示录像：人手支持和机器人支持各一段（spatial03、init20、24 帧、20 个动作），录像仅展示推理链路，不代表完整任务成功。
