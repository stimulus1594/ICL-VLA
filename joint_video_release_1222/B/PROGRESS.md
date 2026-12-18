# B 进度 · joint_video_1222

- role: B
- contract: `72225ec8c3ee7da367d7d2ab2400120c19938d4d77b389b6864b2e4ca5e4b1a5`
- updated UTC: 2026-12-17T04:21:26.101949+00:00
- source: ICL-VLA `main`, fetched commit `22c7e7e4867fc9914915a56e69a013bd1e620644`。
- 资源核对：LIBERO-Ego 2,000/2,000 帧包通过；训练任务 36、训练人手视频 1,800；留出任务 S1/S2/O1/O2 共 200，训练适配器排除。机器人 LeRobot 1,693 episodes 可读。
- r0：16 条真实配对，覆盖 Libero-10/Object/Goal/Spatial；人手 RGB + 独立机器人 RGB support + 机器人 target；适配器 smoke 通过。
- r1：1,516 条完整 train/dev 配对（train 1,225，dev 291），36 训练任务；428 个静态同场景困难负例候选，strict_pair=0（未伪造初态等价）。
- 已完成：`python3 plan.py B`、契约测试 3/3、联合测试 6/6、Ego 预处理检查、adapter tests 3/3。
- 当前交接：等待 A 的 candidate/base 联调；B 未训练独立策略，纯视频闭环评测程序待统一 candidate 接口后运行。

- 2026-12-18 candidate-final2 full replay complete: all 720 rows (human/robot × four held-out tasks × init20–49 × correct/wrong/blank) ran with default full suite limits. All trajectories finite, 0 evaluator errors, 0 task successes. Evidence: `B/audit/final2_full_replay.json`, `B/report/final2_full_report.md`; this is a complete negative result, not a positive success claim.
