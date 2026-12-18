# 第六轮联合视频 C 角色进度

UTC 2026-12-17。仓库由 HTTPS `origin/main` 获取并核对，HEAD `22c7e7e4867fc9914915a56e69a013bd1e620644`；`python3 plan.py C` 已执行，合约 `574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc`。

M0：已读取 GOAL.md、INTERFACE.md、EVIDENCE.md、C/GOAL.md；只操作本机 C 工作区。B 的 pairs-r1-final 与 D 的 retries-r1-handoff2 已在本机 exchange 可验证。A 当前已发布 candidate-dev1 smoke 和 interface-r1，但尚未发布 candidate-final1；C 不将 dev checkpoint 当正式能力证据。

M1/M2：复用 embodied_icl 的 40 个任务机器人/人手子任务标签、LIBERO-Ego manifest、video_icl 的 16 帧缓存和 LeRobot episodes。c_prepare.py 完成双来源实际时间轴映射：机器人 raw state T 映射到 LeRobot episode length，端点保持并标记 approx；人手使用 LIBERO-Ego 实际 n_frames。完整 labels-r1 为 4,000 行（40×50 demo×人手/机器人），matched 3,980，unknown/masked 20，approx 1,932；未用文件名、任务 ID 或标签决定视频输入。

M3：c_adapter.py 提供只读 open_dataset、RGB video、机器人 parquet target、labels/supervision/sample 接口。labels-r0 真实小样为 8 行、双来源四留出任务，已通过 handoff seal/verify；labels-r1 全量同样封存；随后根据 B pairs-r1-v2 的实际 key schema 追加 labels-r2（保留 b_human_key/b_robot_key/b_target_key/b_pair_key/join reason），解决 taskNN/CF episode key 直接 join 缺口。labels-r2 也已 seal/verify。OpenPI 环境中的 14 项联合/适配器测试通过（契约 3/3，joint/bridge/NNX 与 C 全量 14/14），覆盖真实人手/机器人 RGB、状态动作、覆盖唯一性、阶段请求、非法请求、前置条件和无教师视频读取。

M4/M5：c_eval.py 已建立 fail-closed 的 candidate-final1 检查与请求状态合同；REFERENCE_TIMELINES.jsonl 和 SAMPLE_VIDEO_MANIFEST.jsonl 只标 teacher reference，不冒充预测。候选不存在时仅记录 waiting_for_A_candidate_final1；不读取 A 的 dev smoke，不伪造自动定位、指定执行或实际成功率。candidate-final1 到达后运行统一加载入口，保存 auto.jsonl、primary.jsonl、预测时间线、边界/IoU/阶段准确率、序号/名称/错误请求和闭环成功率，随后打包 index-final1。

当前阻塞：A 尚未封存唯一联合 candidate-final1；C 的真实模型闭环验收依赖该外部状态。数据标签、适配器、真实小样和全量数据均已完成并可独立复核。未训练、未修改共享环境、未自动上传。

- candidate-final2（8,000 步，tree `bdf11ef9795a276afa3b1bfc66c691a47182deff8f6eeb9975e1392e6c382bf3`）held-out full-step replay 已完成：human/robot 各 180 rows，4 个任务、init35–49，AUTO + requested/name/wrong-ordinal，共 360 unique rows、840 branches，300-step cap，全部 finite、0 evaluator errors、0 task successes。详情见 `C/audit/c_final2_full_replay.json` 和 `C/report/final2_full_report.md`。
