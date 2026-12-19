# A 角色进度 — joint_video_1222

UTC 2026-12-17. 最新 `origin/main`：d5422f1421f1f312711a2d6f6c0496bb8e801a9c。

- 已完整读取 GOAL.md、INTERFACE.md、EVIDENCE.md、A/GOAL.md。
- 已执行 `export ROLE=A` 语义下的 `python3 plan.py A`：contract `574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc`。
- `test_contract.py -v` 3/3 通过；使用 OPENPI_PY 的 `test_joint/test_bridge/test_nnx` 6/6 通过。
- 已实际核实并加载 `video_icl/outputs/checkpoints/vid_a_robot/s42/19999/params`：24 个文件，模型配置为 16 帧视频、64 global queries、continuous state、robot action expert。
- 真实 converted robot episode 视频已完成 GPU0 联合 smoke：16×224×224×3 uint8 视频、joint 参数 16 组、prepare/sample、AUTO 读出、历史输入路径均运行；无历史与有历史首五步输出 max abs 差 `0.0078125`。
- 目前 B/C/D exchange 尚未发布；A 先完成可运行联合接口、真实机器人数据读取与单卡训练入口，再消费冻结交接。
- 共享存储已经存在并验证 B pairs-r1 (`fab3f15c…f482`)、C labels-r1 (`72ca93ac…34ea`)、D retries-r1-handoff2 (`1ab7a541…d148`)。dependency smoke 读取 B=1,225 train rows/C=4,000 labels/D=1,004 retries；白名单 model input 只含 RGB/target/history/request，metadata 不进入模型。
- 真实 B paired human/robot batch 已跑 action-flow 联合 loss smoke：batch=4、RGB `[4,16,224,224,3]`、动作 `[4,50,32]`、loss 0.07979、grad norm 0.00678；C/D 辅助标签尚未接入该 smoke，按 -1 mask 记录。
- `candidate-dev1` 单树开发检查点已保存、冷加载和真实视频 sample 通过；handoff tree SHA `1b7f9105…d331f07`。`interface-r1` 已发布，tree SHA `c26ff986…bbb15`。
- 8-GPU FSDP real-data smoke 已完成 200 steps（约 1.1–1.5 s/step），最后 step=200 checkpoint `checkpoints/vid_a_robot/joint-dev-200/200` 保存无 Orbax async 错误；flow loss 日志和 checkpoint 保留。首版单 GPU full-tree AdamW OOM（约额外 1GB allocation）作为审计失败证据，开发 filter 已明确限定 `joint/*`。
- FSDP step-200 checkpoint 在同一 8-GPU topology 冷加载通过，单 GPU 复原被 Orbax 正确拒绝（保存 shard topology 不一致）。`candidate-dev2` 已 hard-link 封存并通过 handoff verify，tree SHA `ed9f5616…f76e62`；标记为开发候选，不是最终模型（C/D aux labels 尚未进入训练 loss）。
- `dependency_smoke.json` 记录 B/C/D r1 adapter 可读及白名单字段；当前 C labels 通过 support-key 规范化可匹配约 80.8% B train rows，但 D retries 的 `target_key` 使用 E51 专用键、未完全对应 B target key。A 不把这类不确定配对直接当动作/阶段监督，保留为待修 adapter join 缺口。
- 8-GPU step-200 loss 日志最后步有限（flow loss 约 1.7–2.1，grad norm 有限），Orbax save finalize 明确无错误。`interface-r2` 已封存并验证，tree SHA `f5296bfe…99c3ee`，包含修正后的 FSDP Orbax NNX `value` unwrap loader 和统一 runtime。
- `interface-r3` 已替换为包含最终 FSDP base path、Orbax unwrap、cold-load 和 dependency smoke 代码的接口快照，handoff tree SHA `6c0465b7…545dd4d1`，已 verify。

## 最终里程碑（UTC 2026-12-17）

- 在当前联合接口上完成 8 卡 FSDP 1,000-step 训练：B RGB paired action-flow、C count/segment/stage/verb 辅助标签和 D causal history angle loss 同步求导；step 999 为 `flow=0.408648`、`d_angle=0.001507`、`grad_norm=3.296888`。step-1000 Orbax finalize 无错误。
- D 监督保持明确 `approximate_join`：E51 retry 没有与 B converted target 可证明相同的 scene key，因此只使用真实失败 history + angle 监督，不把 D target 当 B action target。
- 从 `/checkpoints/vid_a_robot/joint-final-1000-dangle/1000` 导出单一自包含 `candidate-final1`，移除 optimizer/train-state；当前 candidate tree SHA 为 `a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`。
- 自包含冷启动在 8 GPU 和 `CUDA_VISIBLE_DEVICES=0` 均通过，输出 `[1,50,32]` finite；真实 B 人手/机器人 paired、AUTO、ordinal、D history endpoint smoke 输出 `[4,50,32]` finite，request_valid 全部为真。
- 因新增 D history training hook，当前源码合约更新为 `9a3ef47f306fa05428e6bdbd2e9df97f186338db3db6ab655c3d988db7fec1a0`；已为 candidate-final1、interface-r4、pairs-r2、labels-r3、retries-r2 重新发布并 verify 当前合约标记。旧 `574b…`/`72225…` 标记保留作历史证据，不再作为当前依赖入口。
- 最终状态、训练指标、冷启动和 endpoint 证据见 `A/audit/final_status.json`；B/C/D 正式闭环能力报告仍待独立节点完成，当前 endpoint smoke 只证明工程路径和输入白名单，不宣称闭环成功率。
- 已补做 task-local LIBERO partial replay：B 24 条（人手/机器人 × correct/wrong/blank，20-step cap，0 success、0 evaluator error）、C 8 条 finite video readout、D 4 条 finite history retry smoke；详情在 `B/C/D/audit/*_final_partial/`，仍按 partial denominator 报告。
- 已审计最新 d5422f14 的 `bc_1217` 补充任务：CPU `test_bc.py` 6/6、B/C dispatch 计划 40/120 groups、pairs repaired preflight train/dev `1225/291`、16 个开发支持 RGB SHA；该补充任务要求 B/C 独立机完成 120/280 全量开发运行，当前只完成 A 侧预检，未把预检冒充交付。
- B 机随后完成并封存 `pairs-bc17r0`：marker tree SHA `c459acfa1ff49a6ac61888cba0d0c31df022d58fed32e4157d59f48066644b4e`，40 groups/120 arms/120 videos+arrays，0 evaluator errors、0 successes；strict split、1,000-batch audit、alignment gradient 和 inheritance audit 均保留。B r1 loader 与 C 独立交付仍未到达。

- B bc17r1 已封存并 verify：tree SHA `10a0f75163f8f3d82b7f07b69a13639623a3b205e5aa5fe37dfc9f5f0d45b503`。A 运行 recipient smoke：1516 rows、1225 train、真实 RGB `[32,16,224,224,3]`、tail mask 51、paired halves/dev protection/interleave rejection/query-time variation/metadata exclusion 全通过；B 40 groups/120 arms 独立 replay 无错误完成。C bc17 独立 marker 仍未到达。

- 2026-12-17 14:42 UTC 启动独立长训 `joint-final-8000-dangle`：8×H20、真实 B/C/D 联合 batch、8,000 steps，输出到新 checkpoint 命名空间；live 状态见 `A/audit/joint_train_final_8000_live.json`。当前候选仍是 1,000 步版本，长训完成前不替换、不声称最终交付。

## candidate-final2 完成（UTC 2026-12-19）

- 8 卡 FSDP `joint-final-8000-dangle` 已完成 8,000 步；step 7999 `flow=0.220758`、`d_angle=0.000615`、`loss=0.254688`，Orbax finalize 无错误。
- 导出并 handoff 自包含 `candidate-final8000`，marker `exchange/candidate-final2.json`，tree SHA256 `bdf11ef9795a276afa3b1bfc66c691a47182deff8f6eeb9975e1392e6c382bf3`。单卡/8 卡冷启动与 human/robot、AUTO/ordinal/history endpoint smoke 均 finite。
- B candidate-final2 full replay 完成 720/720 rows；C 完成 360/360 rows 和 840 branch outcomes；D 完成 1,500/1,500 cells。各角色的 full2 审计与报告已写入 B/C/D 目录。
- D 独立递归 recount 排除旧 cap5/skip-index 工件，处理 1,580 raw rows 中的 80 duplicates，selected 1,500 cells 无 parse/schema/evaluator/nonfinite errors；成功数按 first/history/reset/mismatch 为 1/1/0/1。D exact B scene join 仍不可证明，`completion_claim` 保持 `false`。
