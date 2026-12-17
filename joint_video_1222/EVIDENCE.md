# 12 月 17 日的技术决策

依据为 [22fd0e4 固定快照](https://github.com/stimulus1594/ICL-VLA/tree/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d)。本页不把计划或合成测试当成闭环实测。

## 一、用纯机器人视频模型初始化，人手视频是首要风险

[视频汇总](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/video_icl/outputs/report/REPORT.md#L11-L68) 和 [机器 C 结果](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/video_icl/outputs/report/summary_C.md#L19-L31) 的留出任务均为 S1、S2、O1、O2。无指令条件下，vid_a_robot 在正确视频、错配视频、空视频上分别为 83、2、0 / 200，分任务正确为 31、1、22、29 / 50。保留机器人端已有视觉条件能力，选择该模型 seed 42 第 19999 步，必须核实完整权重仍可读取。S2 的低表现必须保留。

人手 vid_b 双种子为正确 64、错配 65、空 85 / 400。vid_a 正确仅 7/400。换一个独立 SigLIP 也[未可靠解决问题](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/video_icl/outputs/report/REPORT_D_conclusions.md)。[CapPro](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/cappro/outputs/report/REPORT.md#L44-L46) 的无指令诊断也没有建立视频指定新目标的证据。本轮将同一个机器人查询复制成两条训练样本，一条只配人手 RGB，一条只配独立机器人 RGB，在同一策略中学习相同动作。并用同场景异目标样本消除仅靠场景识别任务的捷径。

[CF*、局部上下文及重放对照](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/reports/icl_pi05_design_20261210/PLAN.md#L17-L32) 表明原布局下高分仍可能依赖示范动作。完整轨迹的 138/200 与开环重放 142/200 不能充当纯视频成绩。部署时取消示范状态、动作、原指令、任务 ID、手部追踪和仿真标签。机器人自身当前状态和已发生的交互另行编码。

## 二、索引要真正改变动作

[机器人子任务标签](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/reports/libero_subtask_labels_20261203/REPORT.md#L11-L27) 覆盖 130 任务、6500 条示范，包含 1–4 段。人手数据 1989/2000 的捏合次数可与机器人子任务序列匹配。这是离线标签可用性，不能直接代替定位准确率。标签器使用额外信息，只用于监督或独立评分。训练限于原 36 任务。

[ctx_index](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/ctx_index/outputs/report/REPORT.md#L7-L23) 中仅局部窗口为 100/200，全局为 138/200。[阶段检索](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/pi05_micro_video/research_figures/REPORT.md#L37-L67) 原布局 G 为 126、125 / 200，K 为 87、114 / 200，给过 oracle_stage。[ICI-VLA](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/reports/ici_retrieval_20261209/REPORT.md#L7-L12) 还出现过早换段和旧片段滞后。保留全局通道，在每次重规划按当前观测读局部段。四个核心留出任务均为两段，不能据此宣布长序列自动规划已解决。

[同来源 VLM 成败判别](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/reports/vlm_critic_20261209/REPORT.md#L9-L20) 终局 AUC 可达 0.955，边界 F1@10 仅 0.576。独立 VLM 既不满足单权重推理，也不能直接当作可靠的在线切换器。

## 三、保留重试监督，取消固定增强

[E5.1 训练与评测](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/latent_e51/ll/outputs/report/REPORT_E51_TRAIN.md#L47-L50) 在 ±45° 四次累计 56/90 对 26/90。[第五轮 D](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/fh_mechanism_20261216/D/delivery/D_results/report/CONCLUSION.md) 在 ±37° 增强为 111/132，对照 78/132。[第六轮四机合并](https://github.com/stimulus1594/ICL-VLA/blob/22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d/fh_calibration_r6/combined.json) 显示，外推大角度增强优于原策略，但低于固定符号 15°。±18° 为 24/47 对 37/47。纯增益或时延时空历史 41/77，增强 15/77。原模型留出组无扰动仅首试成功 4/60。不能直接拿 E51-H 做纯视频底座。使用真实失败的命令与运动响应、同场景补偿专家动作做训练，测试不读真实角度、不调用独立模型、不固定放大。

三条线以往没有在同一权重上联合验收。交付的关键证据是一条视频下，自动定位、切换指定子任务、首次失败后利用真实历史改变后续行为，都来自同一个模型。
