# D · 12月22日联合视频模型交互数据

开始 UTC：2026-12-17T12:00:00Z（由本机工作记录补写）

角色：D。main HEAD 与 HTTPS origin/main 均为 22c7e7e4867fc9914915a56e69a013bd1e620644；SSH 12222 获取曾超时，HTTPS fetch 已核对一致。

已读：joint_video_1222/GOAL.md、INTERFACE.md、EVIDENCE.md、D/GOAL.md。已执行 `export ROLE=D; python3 plan.py D`，固定 1500 个正式首试单元，合同指纹 574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc。

M0/M1：本机 8×H20 空闲；E5.1 索引只读核对完成。训练分区 data/e51 有 540 个 L2 train 场景，训练初态 0–29，角度绝对值 25/28/31；440 个场景有真实 B0 失败，共 1004 条 failure，补偿 expert target 1060 条。未读取 joint_video 第六轮评测作为训练数据，未训练，未上传。

下一步：生成 retries-r0 adapter/manifest，小样先交 A 的本机 exchange 目录；随后完成全量 r1，等待 A 的开发检查点再做同策略补采集。

M1 retries-r0/r1 交接完成：r0 20 条，r1 1004 条。handoff verify 成功，tree SHA 见 exchange/retries-*-handoff2.json。

当前阻塞：A 未发布完整联合 candidate-dev1/final 检查点；只有不完整 params.orbax-checkpoint-tmp-0，不能启动同策略失败采集或正式评测，不能伪造 model SHA。

Robot dev1 first wave (180 rows) was discarded from training/evaluation after audit found the collector recorded abs(angle) while the RotatedActions sign remained init-parity, collapsing +28/-28 into one condition. Rows are retained under runs/dev1_train/robot as a negative engineering artifact. Collector corrected to set explicit requested theta for each 0,+28,-28 condition and a fresh run will use runs/dev1_train/robot_explicit.
