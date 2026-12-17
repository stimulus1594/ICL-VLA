# C 标签与时间轴报告（labels-r1）

生成时间：2026-12-17T04:37:11.344958+00:00。协议：JV-1222-C-labels-v1。

全量 4000 行，40 任务×50 demo×两来源；matched=3980，approx=1932，unknown/masked=20。

机器人阶段标签来自 `libero_raw` 的 simulator state/goal/grasp 事件；实际视频长度来自 LeRobot episode。状态时间到视频帧使用端点保持线性映射并标记 approx。人手阶段标签来自 `libero_ego` 的真实 `n_frames` 和 pinch-cycle 映射。

|任务|来源|行数|matched|approx|masked|阶段总数|
|---|---|---:|---:|---:|---:|---:|
|libero_10_task00|human|50|50|0|0|200|
|libero_10_task00|robot|50|50|49|0|200|
|libero_10_task01|human|50|50|0|0|200|
|libero_10_task01|robot|50|50|49|0|200|
|libero_10_task02|human|50|50|0|0|150|
|libero_10_task02|robot|50|50|50|0|150|
|libero_10_task03|human|50|50|0|0|150|
|libero_10_task03|robot|50|50|50|0|150|
|libero_10_task04|human|50|50|0|0|200|
|libero_10_task04|robot|50|50|49|0|200|
|libero_10_task05|human|50|50|0|0|100|
|libero_10_task05|robot|50|50|48|0|100|
|libero_10_task06|human|50|44|0|6|200|
|libero_10_task06|robot|50|50|48|0|200|
|libero_10_task07|human|50|49|0|1|200|
|libero_10_task07|robot|50|50|50|0|200|
|libero_10_task08|human|50|48|0|2|200|
|libero_10_task08|robot|50|50|49|0|200|
|libero_10_task09|human|50|50|0|0|150|
|libero_10_task09|robot|50|50|50|0|150|
|libero_goal_task00|human|50|50|0|0|50|
|libero_goal_task00|robot|50|50|48|0|50|
|libero_goal_task01|human|50|49|0|1|100|
|libero_goal_task01|robot|50|50|49|0|100|
|libero_goal_task02|human|50|50|0|0|100|
|libero_goal_task02|robot|50|50|47|0|100|
|libero_goal_task03|human|50|49|0|1|149|
|libero_goal_task03|robot|50|50|50|0|149|
|libero_goal_task04|human|50|50|0|0|100|
|libero_goal_task04|robot|50|50|46|0|100|
|libero_goal_task05|human|50|50|0|0|50|
|libero_goal_task05|robot|50|50|50|0|50|
|libero_goal_task06|human|50|50|0|0|100|
|libero_goal_task06|robot|50|50|49|0|100|
|libero_goal_task07|human|50|50|0|0|50|
|libero_goal_task07|robot|50|50|47|0|50|
|libero_goal_task08|human|50|50|0|0|100|
|libero_goal_task08|robot|50|50|48|0|100|
|libero_goal_task09|human|50|49|0|1|100|
|libero_goal_task09|robot|50|50|48|0|100|
|libero_object_task00|human|50|48|0|2|100|
|libero_object_task00|robot|50|50|48|0|100|
|libero_object_task01|human|50|48|0|2|100|
|libero_object_task01|robot|50|50|49|0|100|
|libero_object_task02|human|50|50|0|0|100|
|libero_object_task02|robot|50|50|46|0|100|
|libero_object_task03|human|50|50|0|0|100|
|libero_object_task03|robot|50|50|46|0|100|
|libero_object_task04|human|50|50|0|0|100|
|libero_object_task04|robot|50|50|47|0|100|
|libero_object_task05|human|50|47|0|3|100|
|libero_object_task05|robot|50|50|48|0|100|
|libero_object_task06|human|50|50|0|0|100|
|libero_object_task06|robot|50|50|46|0|100|
|libero_object_task07|human|50|50|0|0|100|
|libero_object_task07|robot|50|50|48|0|100|
|libero_object_task08|human|50|50|0|0|100|
|libero_object_task08|robot|50|50|46|0|100|
|libero_object_task09|human|50|49|0|1|100|
|libero_object_task09|robot|50|50|49|0|100|
|libero_spatial_task00|human|50|50|0|0|100|
|libero_spatial_task00|robot|50|50|49|0|100|
|libero_spatial_task01|human|50|50|0|0|100|
|libero_spatial_task01|robot|50|50|49|0|100|
|libero_spatial_task02|human|50|50|0|0|100|
|libero_spatial_task02|robot|50|50|50|0|100|
|libero_spatial_task03|human|50|50|0|0|100|
|libero_spatial_task03|robot|50|50|48|0|100|
|libero_spatial_task04|human|50|50|0|0|100|
|libero_spatial_task04|robot|50|50|49|0|100|
|libero_spatial_task05|human|50|50|0|0|100|
|libero_spatial_task05|robot|50|50|49|0|100|
|libero_spatial_task06|human|50|50|0|0|100|
|libero_spatial_task06|robot|50|50|46|0|100|
|libero_spatial_task07|human|50|50|0|0|100|
|libero_spatial_task07|robot|50|50|48|0|100|
|libero_spatial_task08|human|50|50|0|0|100|
|libero_spatial_task08|robot|50|50|49|0|100|
|libero_spatial_task09|human|50|50|0|0|100|
|libero_spatial_task09|robot|50|50|48|0|100|

## 真实小样本

labels-r0 包含四个留出任务 demo_00 的人手/机器人各一条（8 行），adapter smoke 通过；`exchange/labels-r0.json` 已 seal/verify。

## 未完成项

A 尚未发布唯一 `candidate-final1`；因此本报告不填 AUTO 阶段准确率、边界 F1、时间区间 IoU 或实际子任务成功率。`c_eval.py` fail-closed，发现 candidate-final1 后才启动真实冷加载与 LIBERO 闭环。
