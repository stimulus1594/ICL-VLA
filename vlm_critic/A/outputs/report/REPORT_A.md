# REPORT_A：VLM critic 的数据和评测（A，p5wsv）

脚本 `code/scripts/make_report_a.py` 生成（2026-12-07 21:43:27 UTC）。数字都来自 `vlm_critic/A` 下的文件（`outputs/metrics/`、`outputs/m2/`、`data/`）或任务书第 1 节列出的已有结果文件。打分代码版本见 `DONE_A.json`。

## 0 摘要

- 新回合共 16,800 条（每条一次试验），其中留出任务 2,400 条、成功 619 条；重跑的留出格子和已有结果的对照见第 1.2 节。
- GVL（Qwen3-VL-8B，只作描述，不进第 6 节的选择）：`demo_gx` test_unseen 示范上的 ρ 0.615 [0.586, 0.644]，`rollout` test_unseen 最终进度的 AUC 0.786 [0.767, 0.804]（第 3.y 节）。
- 主指标 `rollout` test_unseen 的 AUC_end 和其他几个数（点估计，区间见第 3 节）：

| 方法 | rollout val | rollout unseen | rollout seen | demo_gx unseen | demo_gx unseen F1@10 | branch unseen |
|---|---|---|---|---|---|---|
| critic（最终进度） | 0.490 | 0.536 | 0.543 | 0.711 | 0.412 | 无 |
| critic（成功概率头） | 0.799 | 0.556 | 0.859 | 1.000 | 无 | 无 |
| critic_s2k | 0.656 | 0.582 | 0.696 | 0.759 | 0.496 | 无 |
| DGAC 价值（最终进度读出） | 0.725 | 0.549 | 0.749 | 0.878 | 0.418 | 无 |
| DGAC 价值（成功概率头） | 0.823 | 0.543 | 0.864 | 0.995 | 无 | 无 |
| 进度回归 | 0.515 | 0.357 | 0.576 | 0.860 | 0.557 | 无 |
| SigLIP 余弦 | 0.854 | 0.793 | 0.845 | 0.742 | 0.461 | 无 |
| t/T | 0.500 | 0.500 | 0.500 | 0.500 | 0.917 | 无 |
| Qwen3-VL-8B 只答 | 0.855 | 0.702 | 0.836 | 0.710 | 0.246 | 0.292 |
| Qwen3-VL-8B 推理 | 0.810 | 0.664 | 0.811 | 0.642 | 0.323 | 0.421 |
| RoboReward-8B | 0.754 | 0.583 | 0.756 | 0.581 | 无 | 0.642 |
| SOLE-R1-8B | 0.747 | 0.776 | 0.766 | 0.733 | 无 | 0.623 |
| Robometer-4B | 0.937 | 0.883 | 0.933 | 0.786 | 无 | 0.755 |
| Qwen3.5-9B 只答 | 0.873 | 0.808 | 0.863 | 0.765 | 0.290 | 0.436 |

## 1 新回合（第 3.2 节）

### 1.1 格子和成功次数

每格 50 次，初始状态 0–49，seed 7，replan 5，`layout_eval --perturb none`（`layout_m1`），策略代码 `pc_b_m1`，录制代码 `vc_rec_v1`。训练任务一列是 36 个任务合计（1,800 次）。

| 模型 | 检查点 | 指令 | S1 | S2 | O1 | O2 | 36 个训练任务 |
|---|---|---|---|---|---|---|---|
| b32 | 10000 | true | 41/50 | 0/50 | 14/50 | 26/50 | 1229/1800 |
| b32 | 20000 | true | 27/50 | 7/50 | 30/50 | 35/50 | — |
| b32 | 29999 | true | 28/50 | 8/50 | 11/50 | 36/50 | 1472/1800 |
| b32 | 29999 | butter | — | — | 38/50 | 0/50 | — |
| b32 | 29999 | empty | — | — | 3/50 | 2/50 | 237/1800 |
| b36 | 10000 | true | 35/50 | 2/50 | 0/50 | 6/50 | 1345/1800 |
| b36 | 20000 | true | 26/50 | 0/50 | 7/50 | 13/50 | — |
| b36 | 29999 | true | 7/50 | 1/50 | 2/50 | 3/50 | 1667/1800 |
| b36 | 29999 | butter | — | — | 29/50 | 0/50 | — |
| b36 | 29999 | empty | — | — | 2/50 | 31/50 | — |
| b0 | 10000 | true | 8/50 | 12/50 | 0/50 | 25/50 | 1666/1800 |
| b0 | 20000 | true | 5/50 | 9/50 | 0/50 | 7/50 | — |
| b0 | 29999 | true | 9/50 | 14/50 | 0/50 | 4/50 | 1729/1800 |
| b0 | 29999 | butter | — | — | 0/50 | 13/50 | — |
| b0 | 29999 | empty | — | — | 0/50 | 43/50 | 785/1800 |

### 1.2 复现核对

和已有结果逐次比成败和步数（`outputs/m2/repro_check.json`）：48 个留出格子 2400 次里不一致 0 次（0 个格子有差异，单格成功次数最多差 0）；成功 619 次，原来 619 次。8 个门槛格子 400 次里不一致 0 次。结束时别的物体在目标区域的失败：重跑 883 次，原来 883 次（失败共 1781 次）。

### 1.3 每个集合、每个角色的回合

回合数是索引里这个来源和角色的全部回合（`demo_gx` 是 HDF5 示范加 gxllll 失败）；查询数是查询文件里的。`demo_gx` 的 val、test_seen 的 `done` 只做 36 个有 gxllll 失败的任务（AUC 用），`sub` 做全部示范。

| 集合 | 角色 | 回合 | 成功 | 失败 | done 回合 | done 查询 | sub 回合 | sub 查询 |
|---|---|---|---|---|---|---|---|---|
| demo_gx | train | 5645 | 5024 | 621 | — | — | — | — |
| demo_gx | val | 847 | 626 | 221 | 397 | 14006 | 630 | 45397 |
| demo_gx | test_seen | 856 | 625 | 231 | 402 | 14351 | 630 | 45950 |
| demo_gx | test_unseen | 352 | 198 | 154 | 350 | 9370 | 200 | 10734 |
| rollout | train | 11520 | 8125 | 3395 | — | — | — | — |
| rollout | val | 1440 | 1003 | 437 | 1440 | 33415 | 360 | 44706 |
| rollout | test_seen | 1440 | 1002 | 438 | 1440 | 33391 | 360 | 44853 |
| rollout | test_unseen | 2400 | 619 | 1781 | 2400 | 58010 | 800 | 67086 |
| branch | train | 5760 | 2159 | 3601 | — | — | — | — |
| branch | val | 720 | 301 | 419 | 720 | 1440 | — | — |
| branch | test_seen | 720 | 297 | 423 | 720 | 1440 | — | — |
| branch | test_unseen | 1800 | 812 | 988 | 1800 | 3600 | — | — |

### 1.4 抓错物体

留出任务失败回合里，结束时别的物体在目标区域（`.layout.json` 里目标以外物体的 `goal_predicates.at_end`）的次数：

| 任务 | 别的物体在目标区域 | 其余失败 |
|---|---|---|
| S1 | 103 | 161 |
| S2 | 156 | 241 |
| O1 | 426 | 188 |
| O2 | 198 | 308 |
| 合计 | 883 | 898 |

### 1.5 抓取规则的核对

train 角色的成功回合里只抓了一段的 8105 个抓取子任务：第一段抓取规则和 eicl 原规则相差不超过 5 帧的有 8105 个（100.0%，要求 ≥ 95%）。抓了不止一段的 623 个：差的中位数 0.0 帧，平均 26.0 帧，90% 分位 78.8 帧，不超过 5 帧的 431 个（`outputs/m2/grasp_rule_check.json`）。

## 2 画面统一和子任务

### 2.1 画面统一（`vc.frames`）

所有来源、所有方法都走 `vc.frames.unify_bytes`：HDF5、Minhao 转 180°（原始 robosuite 方向），gxllll 和新回合本来是正的；128×128 的来源用 PIL 双三次放大到 256×256；JPEG 质量 95（4:2:0）编码一次，读出时只解码。新回合存的就是这一步的输出（`vcrec.record_eval`），已有来源的统一 JPEG 缓存在 `data/frames/`。下图是同一个任务（O2）不同来源第 0 帧和最后一帧、以及 S1 的示范和 Minhao 续写（Minhao 的渲染器不同，机械臂颜色不一样）：

![sources](figures/sources.png)

### 2.2 子任务名字和文字的对照表

106 个名字（`vc.labels.subtask_text`）。同一个名字在同一任务里有同类物体时文字带编号，所以有的名字对应两种文字，共 113 行：

| 名字 | 文字 | 任务数 |
|---|---|---|
| close microwave_1 | the microwave is closed | 2 |
| close white_cabinet_1_bottom_region | the bottom drawer of the white cabinet is closed | 3 |
| close white_cabinet_1_top_region | the top drawer of the white cabinet is closed | 1 |
| close wooden_cabinet_1_top_region | the top drawer of the cabinet is closed | 5 |
| grasp akita_black_bowl_1 | the robot has grasped the black bowl | 27 |
| grasp akita_black_bowl_1 | the robot has grasped the black bowl 1 | 3 |
| grasp akita_black_bowl_2 | the robot has grasped the black bowl | 2 |
| grasp akita_black_bowl_2 | the robot has grasped the black bowl 2 | 3 |
| grasp akita_black_bowl_3 | the robot has grasped the black bowl | 1 |
| grasp alphabet_soup_1 | the robot has grasped the alphabet soup | 6 |
| grasp bbq_sauce_1 | the robot has grasped the bbq sauce | 1 |
| grasp black_book_1 | the robot has grasped the black book | 12 |
| grasp butter_1 | the robot has grasped the butter | 5 |
| grasp butter_2 | the robot has grasped the butter | 1 |
| grasp chefmate_8_frypan_1 | the robot has grasped the frying pan | 6 |
| grasp chocolate_pudding_1 | the robot has grasped the chocolate pudding | 6 |
| grasp cream_cheese_1 | the robot has grasped the cream cheese | 6 |
| grasp ketchup_1 | the robot has grasped the ketchup | 4 |
| grasp milk_1 | the robot has grasped the milk | 2 |
| grasp moka_pot_1 | the robot has grasped the moka pot | 3 |
| grasp moka_pot_1 | the robot has grasped the moka pot 1 | 1 |
| grasp moka_pot_2 | the robot has grasped the moka pot 2 | 1 |
| grasp new_salad_dressing_1 | the robot has grasped the salad dressing | 1 |
| grasp orange_juice_1 | the robot has grasped the orange juice | 2 |
| grasp porcelain_mug_1 | the robot has grasped the white mug | 5 |
| grasp red_coffee_mug_1 | the robot has grasped the red coffee mug | 4 |
| grasp salad_dressing_1 | the robot has grasped the salad dressing | 1 |
| grasp tomato_sauce_1 | the robot has grasped the tomato sauce | 5 |
| grasp white_bowl_1 | the robot has grasped the white bowl | 3 |
| grasp white_yellow_mug_1 | the robot has grasped the white and yellow mug | 5 |
| grasp wine_bottle_1 | the robot has grasped the wine bottle | 4 |
| grasp yellow_book_1 | the robot has grasped the yellow book | 2 |
| grasp yellow_book_2 | the robot has grasped the yellow book | 1 |
| in akita_black_bowl_1 white_cabinet_1_bottom_region | the black bowl is in the bottom drawer of the white cabinet | 2 |
| in akita_black_bowl_1 white_cabinet_1_top_region | the black bowl is in the top drawer of the white cabinet | 1 |
| in akita_black_bowl_1 wooden_cabinet_1_top_region | the black bowl is in the top drawer of the cabinet | 3 |
| in akita_black_bowl_1 wooden_tray_1_contain_region | the black bowl 1 is in the tray | 1 |
| in akita_black_bowl_1 wooden_tray_1_contain_region | the black bowl is in the tray | 1 |
| in akita_black_bowl_2 wooden_tray_1_contain_region | the black bowl 2 is in the tray | 1 |
| in alphabet_soup_1 basket_1_contain_region | the alphabet soup is in the basket | 5 |
| in alphabet_soup_1 wooden_tray_1_contain_region | the alphabet soup is in the tray | 1 |
| in bbq_sauce_1 basket_1_contain_region | the bbq sauce is in the basket | 1 |
| in black_book_1 desk_caddy_1_back_contain_region | the black book is in the back compartment of the caddy | 2 |
| in black_book_1 desk_caddy_1_front_contain_region | the black book is in the front compartment of the caddy | 3 |
| in black_book_1 desk_caddy_1_left_contain_region | the black book is in the left compartment of the caddy | 3 |
| in black_book_1 desk_caddy_1_right_contain_region | the black book is in the right compartment of the caddy | 3 |
| in black_book_1 wooden_two_layer_shelf_1_top_region | the black book is on the top layer of the shelf | 1 |
| in butter_1 basket_1_contain_region | the butter is in the basket | 3 |
| in butter_1 wooden_cabinet_1_top_region | the butter is in the top drawer of the cabinet | 1 |
| in butter_1 wooden_tray_1_contain_region | the butter is in the tray | 1 |
| in butter_2 wooden_cabinet_1_top_region | the butter is in the top drawer of the cabinet | 1 |
| in chefmate_8_frypan_1 wooden_two_layer_shelf_1_bottom_region | the frying pan is on the bottom layer of the shelf | 1 |
| in chefmate_8_frypan_1 wooden_two_layer_shelf_1_top_region | the frying pan is on the top layer of the shelf | 1 |
| in chocolate_pudding_1 basket_1_contain_region | the chocolate pudding is in the basket | 1 |
| in chocolate_pudding_1 wooden_cabinet_1_top_region | the chocolate pudding is in the top drawer of the cabinet | 1 |
| in chocolate_pudding_1 wooden_tray_1_contain_region | the chocolate pudding is in the tray | 1 |
| in cream_cheese_1 basket_1_contain_region | the cream cheese is in the basket | 4 |
| in cream_cheese_1 wooden_tray_1_contain_region | the cream cheese is in the tray | 1 |
| in ketchup_1 basket_1_contain_region | the ketchup is in the basket | 2 |
| in ketchup_1 white_cabinet_1_top_region | the ketchup is in the top drawer of the white cabinet | 1 |
| in ketchup_1 wooden_tray_1_contain_region | the ketchup is in the tray | 1 |
| in milk_1 basket_1_contain_region | the milk is in the basket | 2 |
| in new_salad_dressing_1 wooden_tray_1_contain_region | the salad dressing is in the tray | 1 |
| in orange_juice_1 basket_1_contain_region | the orange juice is in the basket | 2 |
| in salad_dressing_1 basket_1_contain_region | the salad dressing is in the basket | 1 |
| in tomato_sauce_1 basket_1_contain_region | the tomato sauce is in the basket | 4 |
| in tomato_sauce_1 wooden_tray_1_contain_region | the tomato sauce is in the tray | 1 |
| in white_yellow_mug_1 microwave_1_heating_region | the white and yellow mug is in the microwave | 1 |
| in wine_bottle_1 white_cabinet_1_bottom_region | the wine bottle is in the bottom drawer of the white cabinet | 1 |
| in yellow_book_1 wooden_two_layer_shelf_1_bottom_region | the yellow book is on the bottom layer of the shelf | 1 |
| in yellow_book_1 wooden_two_layer_shelf_1_top_region | the yellow book is on the top layer of the shelf | 1 |
| on akita_black_bowl_1 akita_black_bowl_2 | the black bowl 1 is on the black bowl 2 | 2 |
| on akita_black_bowl_1 flat_stove_1_cook_region | the black bowl is on the stove | 1 |
| on akita_black_bowl_1 plate_1 | the black bowl is on the plate | 14 |
| on akita_black_bowl_1 white_cabinet_1_top_side | the black bowl is on top of the white cabinet | 2 |
| on akita_black_bowl_1 wooden_cabinet_1_top_side | the black bowl is on top of the cabinet | 3 |
| on akita_black_bowl_2 akita_black_bowl_1 | the black bowl 2 is on the black bowl 1 | 1 |
| on akita_black_bowl_2 akita_black_bowl_3 | the black bowl 2 is on the black bowl 3 | 1 |
| on akita_black_bowl_2 plate_1 | the black bowl is on the plate | 1 |
| on akita_black_bowl_2 wooden_cabinet_1_top_side | the black bowl is on top of the cabinet | 1 |
| on akita_black_bowl_3 plate_1 | the black bowl is on the plate | 1 |
| on chefmate_8_frypan_1 flat_stove_1_cook_region | the frying pan is on the stove | 3 |
| on chefmate_8_frypan_1 wooden_two_layer_shelf_1_top_side | the frying pan is on top of the shelf | 1 |
| on chocolate_pudding_1 living_room_table_plate_left_region | the chocolate pudding is to the left of the plate | 1 |
| on chocolate_pudding_1 living_room_table_plate_right_region | the chocolate pudding is to the right of the plate | 2 |
| on cream_cheese_1 akita_black_bowl_1 | the cream cheese is on the black bowl | 1 |
| on moka_pot_1 flat_stove_1_cook_region | the moka pot 1 is on the stove | 1 |
| on moka_pot_1 flat_stove_1_cook_region | the moka pot is on the stove | 3 |
| on moka_pot_2 flat_stove_1_cook_region | the moka pot 2 is on the stove | 1 |
| on plate_1 main_table_stove_front_region | the plate is in front of the stove | 1 |
| on porcelain_mug_1 plate_1 | the white mug is on the plate | 3 |
| on porcelain_mug_1 plate_1 | the white mug is on the plate 1 | 1 |
| on porcelain_mug_1 study_table_desk_caddy_right_region | the white mug is to the right of the caddy | 1 |
| on red_coffee_mug_1 plate_1 | the red coffee mug is on the plate | 2 |
| on red_coffee_mug_1 plate_2 | the red coffee mug is on the plate | 1 |
| on red_coffee_mug_1 study_table_desk_caddy_right_region | the red coffee mug is to the right of the caddy | 1 |
| on white_bowl_1 kitchen_table_plate_right_region | the white bowl is to the right of the plate | 1 |
| on white_bowl_1 plate_1 | the white bowl is on the plate | 1 |
| on white_bowl_1 wooden_two_layer_shelf_1_top_side | the white bowl is on top of the shelf | 1 |
| on white_yellow_mug_1 kitchen_table_porcelain_mug_front_region | the white and yellow mug is in front of the white mug | 1 |
| on white_yellow_mug_1 plate_2 | the white and yellow mug is on the plate | 1 |
| on white_yellow_mug_1 plate_2 | the white and yellow mug is on the plate 2 | 1 |
| on white_yellow_mug_1 study_table_desk_caddy_right_region | the white and yellow mug is to the right of the caddy | 1 |
| on wine_bottle_1 wine_rack_1_top_region | the wine bottle is on the wine rack | 2 |
| on wine_bottle_1 wooden_cabinet_1_top_side | the wine bottle is on top of the cabinet | 1 |
| on yellow_book_2 wooden_two_layer_shelf_1_top_side | the yellow book is on top of the shelf | 1 |
| open microwave_1 | the microwave is open | 1 |
| open white_cabinet_1_top_region | the top drawer of the white cabinet is open | 1 |
| open wooden_cabinet_1_bottom_region | the bottom drawer of the cabinet is open | 1 |
| open wooden_cabinet_1_middle_region | the middle drawer of the cabinet is open | 1 |
| open wooden_cabinet_1_top_region | the top drawer of the cabinet is open | 4 |
| turnoff flat_stove_1 | the stove is turned off | 1 |
| turnon flat_stove_1 | the stove is turned on | 6 |

### 2.3 示范之间子任务顺序不一致的任务

8 个：

| suite | 任务 | 顺序 × 示范数 |
|---|---|---|
| libero_goal | open_the_top_drawer_and_put_the_bowl_inside | open wooden_cabinet_1_top_region → grasp akita_black_bowl_1 → in akita_black_bowl_1 wooden_cabinet_1_top_region ×49; grasp akita_black_bowl_1 → in akita_black_bowl_1 wooden_cabinet_1_top_region ×1 |
| libero_10 | LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate | grasp porcelain_mug_1 → on porcelain_mug_1 plate_1 → grasp chocolate_pudding_1 → on chocolate_pudding_1 living_room_table_plate_right_region ×44; grasp porcelain_mug_1 → grasp chocolate_pudding_1 → on chocolate_pudding_1 living_room_table_plate_right_region → on porcelain_mug_1 plate_1 ×5; grasp porcelain_mug_1 → grasp chocolate_pudding_1 → on porcelain_mug_1 plate_1 → on chocolate_pudding_1 living_room_table_plate_right_region ×1 |
| libero_10 | KITCHEN_SCENE8_put_both_moka_pots_on_the_stove | grasp moka_pot_2 → on moka_pot_2 flat_stove_1_cook_region → grasp moka_pot_1 → on moka_pot_1 flat_stove_1_cook_region ×48; grasp moka_pot_1 → grasp moka_pot_2 → on moka_pot_1 flat_stove_1_cook_region → on moka_pot_2 flat_stove_1_cook_region ×1; grasp moka_pot_1 → grasp moka_pot_2 → on moka_pot_2 flat_stove_1_cook_region → on moka_pot_1 flat_stove_1_cook_region ×1 |
| libero_90 | KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | open wooden_cabinet_1_top_region → grasp akita_black_bowl_1 → in akita_black_bowl_1 wooden_cabinet_1_top_region ×44; grasp akita_black_bowl_1 → in akita_black_bowl_1 wooden_cabinet_1_top_region → open wooden_cabinet_1_top_region ×6 |
| libero_90 | KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf | in chefmate_8_frypan_1 wooden_two_layer_shelf_1_bottom_region ×25; grasp chefmate_8_frypan_1 → in chefmate_8_frypan_1 wooden_two_layer_shelf_1_bottom_region ×25 |
| libero_90 | LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray | grasp ketchup_1 → in ketchup_1 wooden_tray_1_contain_region ×49; in ketchup_1 wooden_tray_1_contain_region ×1 |
| libero_90 | LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray | grasp akita_black_bowl_1 → on akita_black_bowl_1 akita_black_bowl_2 → grasp akita_black_bowl_2 → in akita_black_bowl_2 wooden_tray_1_contain_region ×43; grasp akita_black_bowl_1 → grasp akita_black_bowl_2 → in akita_black_bowl_2 wooden_tray_1_contain_region → on akita_black_bowl_1 akita_black_bowl_2 ×6; grasp akita_black_bowl_1 → grasp akita_black_bowl_2 → on akita_black_bowl_1 akita_black_bowl_2 → in akita_black_bowl_2 wooden_tray_1_contain_region ×1 |
| libero_90 | LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray | grasp akita_black_bowl_2 → on akita_black_bowl_2 akita_black_bowl_1 → grasp akita_black_bowl_1 → in akita_black_bowl_1 wooden_tray_1_contain_region ×37; grasp akita_black_bowl_2 → grasp akita_black_bowl_1 → in akita_black_bowl_1 wooden_tray_1_contain_region → on akita_black_bowl_2 akita_black_bowl_1 ×10; grasp akita_black_bowl_2 → grasp akita_black_bowl_1 → on akita_black_bowl_2 akita_black_bowl_1 → in akita_black_bowl_1 wooden_tray_1_contain_region ×3 |

## 3 指标

区间是 1000 次按簇重采样的 95% 区间（第 3.6 节）。没有的指标写“无”。阈值和读出都只在同一集合的 val 上选。

### 3.0 方法

f 是第 3.4 节缩小子集的比例（val 和 test_seen；test_unseen 都不缩）。

| 方法 | 说明 | f | 打分时的代码版本 |
|---|---|---|---|
| critic（最终进度） | critic 主模型（`$CR/outputs/models/critic`），最终进度读出 | — | vc_a_m4 |
| critic（成功概率头） | critic 主模型，成功概率头 | — | vc_a_m4 |
| critic_s2k | critic 第 2,000 步的变体 | — | vc_a_m4 |
| DGAC 价值（最终进度读出） | DGAC 价值（只训成功概率头），按价值的阈值读出 | — | vc_a_m4 |
| DGAC 价值（成功概率头） | DGAC 价值，成功概率头 | — | vc_a_m4 |
| 进度回归 | 进度回归 | — | vc_a_m4 |
| SigLIP 余弦 | SigLIP 余弦 | — | vc_a_m4 |
| t/T | t/T | — | vc_a_m4 |
| Qwen3-VL-8B 只答 | Qwen3-VL-8B-Instruct（0c351dd），只答模式 | 1.0 | vc_a_m4 |
| Qwen3-VL-8B 推理 | 同上，推理模式（f = 1/2） | 0.5 | vc_a_m4 |
| GVL（Qwen3-VL-8B） | Qwen3-VL-8B-Instruct，GVL 式 16 帧 | 1.0 | vc_a_m4 |
| RoboReward-8B | RoboReward-8B（3a185b4），1–5 分期望 | 1.0 | vc_a_m4 |
| SOLE-R1-8B | SOLE-R1-8B（4b322fb），进度 % | 1.0 | vc_a_m4 |
| Robometer-4B | Robometer-4B（beef63b），最后一帧成功概率 | 1.0 | vc_a_m4 |
| Robometer-4B 进度头 | Robometer-4B，最后一帧进度（只用来算 ρ） | 1.0 | vc_a_m4 |
| Qwen3.5-9B 只答 | Qwen3.5-9B（c202236），只答模式 | 1.0 | vc_a_m4 |

### rollout · test_unseen

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 初始状态先验 AUC | FPR_wrong / 其余失败 | 误报 | 提前 |
|---|---|---|---|---|---|---|---|---|---|
| critic（最终进度） | 0.536 [0.512, 0.559] | 0.481 [0.458, 0.504] | 0.111 [0.092, 0.130] | 0.048 [0.034, 0.063] | 0.889 [0.873, 0.903] | 0.607 [0.569, 0.637] | 0.005 / 0.016 | 0.010 | 0.006 |
| critic（成功概率头） | 0.556 [0.533, 0.579] | 0.432 [0.404, 0.462] | 无 | 无 | 无 | 0.607 [0.569, 0.637] | 0.872 / 0.232 | 0.689 | 0.431 |
| critic_s2k | 0.582 [0.555, 0.610] | 0.550 [0.530, 0.567] | 0.328 [0.295, 0.366] | 0.238 [0.211, 0.269] | 0.850 [0.829, 0.872] | 0.607 [0.569, 0.637] | 0.009 / 0.073 | 0.042 | 0.045 |
| DGAC 价值（最终进度读出） | 0.549 [0.529, 0.571] | 0.431 [0.415, 0.448] | 0.215 [0.195, 0.236] | 0.157 [0.139, 0.175] | 0.918 [0.904, 0.931] | 0.607 [0.569, 0.637] | 0.999 / 0.421 | 0.707 | 0.320 |
| DGAC 价值（成功概率头） | 0.543 [0.519, 0.568] | 0.418 [0.388, 0.450] | 无 | 无 | 无 | 0.607 [0.569, 0.637] | 0.949 / 0.135 | 0.620 | 0.220 |
| 进度回归 | 0.357 [0.337, 0.378] | 0.430 [0.404, 0.455] | 0.407 [0.380, 0.435] | 0.324 [0.295, 0.353] | 0.989 [0.986, 0.992] | 0.607 [0.569, 0.637] | 1.000 / 0.605 | 0.801 | 0.590 |
| SigLIP 余弦 | 0.793 [0.778, 0.809] | 0.500 [0.500, 0.500] | 0.258 [0.227, 0.289] | 0.134 [0.109, 0.160] | 0.943 [0.936, 0.949] | 0.607 [0.569, 0.637] | 0.122 / 0.341 | 0.232 | 0.588 |
| t/T | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.284 [0.255, 0.312] | 0.096 [0.079, 0.113] | 1.000 [1.000, 1.000] | 0.607 [0.569, 0.637] | 1.000 / 1.000 | 1.000 | 0.000 |
| Qwen3-VL-8B 只答 | 0.702 [0.678, 0.726] | 0.547 [0.521, 0.573] | 0.161 [0.131, 0.192] | 0.088 [0.064, 0.112] | 0.739 [0.713, 0.767] | 0.607 [0.569, 0.637] | 0.901 / 0.390 | 0.869 | 0.884 |
| Qwen3-VL-8B 推理 | 0.664 [0.641, 0.687] | 0.517 [0.486, 0.547] | 0.221 [0.190, 0.252] | 0.147 [0.120, 0.172] | 0.586 [0.551, 0.619] | 0.607 [0.569, 0.637] | 0.860 / 0.480 | 0.963 | 0.948 |
| RoboReward-8B | 0.583 [0.554, 0.611] | 0.528 [0.504, 0.554] | 无 | 无 | 无 | 0.607 [0.569, 0.637] | 0.737 / 0.321 | 0.774 | 0.714 |
| SOLE-R1-8B | 0.776 [0.755, 0.797] | 0.506 [0.495, 0.521] | 无 | 无 | 0.884 [0.872, 0.896] | 0.607 [0.569, 0.637] | 0.181 / 0.355 | 0.718 | 0.905 |
| Robometer-4B（可能见过） | 0.883 [0.869, 0.897] | 0.384 [0.358, 0.410] | 无 | 无 | 无 | 0.607 [0.569, 0.637] | 0.527 / 0.352 | 0.710 | 0.748 |
| Robometer-4B 进度头（可能见过） | 0.752 [0.734, 0.769] | 0.571 [0.543, 0.600] | 无 | 无 | 0.955 [0.950, 0.959] | 0.607 [0.569, 0.637] | 0.726 / 0.439 | 0.749 | 0.784 |
| Qwen3.5-9B 只答 | 0.808 [0.787, 0.829] | 0.526 [0.499, 0.555] | 0.240 [0.212, 0.270] | 0.125 [0.100, 0.149] | 0.754 [0.732, 0.775] | 0.607 [0.569, 0.637] | 0.789 / 0.307 | 0.725 | 0.788 |

### rollout · test_seen

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 初始状态先验 AUC | FPR_wrong / 其余失败 | 误报 | 提前 |
|---|---|---|---|---|---|---|---|---|---|
| critic（最终进度） | 0.543 [0.519, 0.569] | 0.500 [0.500, 0.500] | 0.648 [0.613, 0.679] | 0.536 [0.498, 0.568] | 0.920 [0.906, 0.932] | 0.508 [0.469, 0.544] | 无 | 0.164 | 0.037 |
| critic（成功概率头） | 0.859 [0.839, 0.881] | 0.503 [0.486, 0.525] | 无 | 无 | 无 | 0.508 [0.469, 0.544] | 无 | 0.400 | 0.541 |
| critic_s2k | 0.696 [0.673, 0.721] | 0.506 [0.500, 0.514] | 0.653 [0.618, 0.686] | 0.560 [0.523, 0.593] | 0.926 [0.908, 0.941] | 0.508 [0.469, 0.544] | 无 | 0.212 | 0.130 |
| DGAC 价值（最终进度读出） | 0.749 [0.730, 0.770] | 0.491 [0.476, 0.499] | 0.429 [0.394, 0.462] | 0.282 [0.252, 0.311] | 0.985 [0.982, 0.987] | 0.508 [0.469, 0.544] | 无 | 0.429 | 0.333 |
| DGAC 价值（成功概率头） | 0.864 [0.841, 0.885] | 0.520 [0.501, 0.541] | 无 | 无 | 无 | 0.508 [0.469, 0.544] | 无 | 0.397 | 0.315 |
| 进度回归 | 0.576 [0.548, 0.604] | 0.529 [0.502, 0.551] | 0.694 [0.657, 0.729] | 0.599 [0.559, 0.636] | 0.999 [0.999, 0.999] | 0.508 [0.469, 0.544] | 无 | 0.589 | 0.499 |
| SigLIP 余弦 | 0.845 [0.828, 0.862] | 0.500 [0.500, 0.500] | 0.368 [0.330, 0.409] | 0.225 [0.193, 0.258] | 0.954 [0.947, 0.960] | 0.508 [0.469, 0.544] | 无 | 0.288 | 0.760 |
| t/T | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.526 [0.490, 0.564] | 0.178 [0.153, 0.204] | 1.000 [1.000, 1.000] | 0.508 [0.469, 0.544] | 无 | 1.000 | 0.000 |
| Qwen3-VL-8B 只答 | 0.836 [0.818, 0.854] | 0.432 [0.412, 0.454] | 0.213 [0.182, 0.243] | 0.121 [0.094, 0.147] | 0.675 [0.632, 0.717] | 0.508 [0.469, 0.544] | 无 | 0.578 | 0.785 |
| Qwen3-VL-8B 推理 | 0.811 [0.779, 0.839] | 0.492 [0.445, 0.537] | 0.212 [0.163, 0.253] | 0.171 [0.131, 0.211] | 0.469 [0.394, 0.539] | 0.509 [0.461, 0.550] | 无 | 0.963 | 0.943 |
| RoboReward-8B | 0.756 [0.737, 0.773] | 0.553 [0.534, 0.572] | 无 | 无 | 无 | 0.508 [0.469, 0.544] | 无 | 0.395 | 0.516 |
| SOLE-R1-8B | 0.766 [0.745, 0.786] | 0.496 [0.484, 0.508] | 无 | 无 | 0.773 [0.764, 0.781] | 0.508 [0.469, 0.544] | 无 | 0.429 | 0.711 |
| Robometer-4B | 0.933 [0.923, 0.944] | 0.567 [0.544, 0.591] | 无 | 无 | 无 | 0.508 [0.469, 0.544] | 无 | 0.311 | 0.693 |
| Robometer-4B 进度头 | 0.896 [0.883, 0.911] | 0.477 [0.453, 0.501] | 无 | 无 | 0.926 [0.921, 0.931] | 0.508 [0.469, 0.544] | 无 | 0.349 | 0.720 |
| Qwen3.5-9B 只答 | 0.863 [0.846, 0.880] | 0.455 [0.433, 0.480] | 0.300 [0.265, 0.333] | 0.165 [0.138, 0.189] | 0.736 [0.711, 0.761] | 0.508 [0.469, 0.544] | 无 | 0.518 | 0.721 |

### rollout · val

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 初始状态先验 AUC | FPR_wrong / 其余失败 | 误报 | 提前 |
|---|---|---|---|---|---|---|---|---|---|
| critic（最终进度） | 0.490 | 0.502 | 0.648 | 0.527 | 0.914 | 0.543 | 无 | 0.178 | 0.039 |
| critic（成功概率头） | 0.799 | 0.505 | 无 | 无 | 无 | 0.543 | 无 | 0.524 | 0.597 |
| critic_s2k | 0.656 | 0.509 | 0.643 | 0.522 | 0.921 | 0.543 | 无 | 0.229 | 0.142 |
| DGAC 价值（最终进度读出） | 0.725 | 0.466 | 0.430 | 0.272 | 0.984 | 0.543 | 无 | 0.471 | 0.329 |
| DGAC 价值（成功概率头） | 0.823 | 0.517 | 无 | 无 | 无 | 0.543 | 无 | 0.453 | 0.316 |
| 进度回归 | 0.515 | 0.520 | 0.716 | 0.616 | 0.998 | 0.543 | 无 | 0.657 | 0.502 |
| SigLIP 余弦 | 0.854 | 0.500 | 0.369 | 0.240 | 0.961 | 0.543 | 无 | 0.240 | 0.761 |
| t/T | 0.500 | 0.500 | 0.536 | 0.182 | 1.000 | 0.543 | 无 | 1.000 | 0.000 |
| Qwen3-VL-8B 只答 | 0.855 | 0.430 | 0.252 | 0.145 | 0.667 | 0.543 | 无 | 0.577 | 0.784 |
| Qwen3-VL-8B 推理 | 0.810 | 0.503 | 0.261 | 0.180 | 0.446 | 0.531 | 无 | 0.952 | 0.941 |
| RoboReward-8B | 0.754 | 0.555 | 无 | 无 | 无 | 0.543 | 无 | 0.412 | 0.541 |
| SOLE-R1-8B | 0.747 | 0.495 | 无 | 无 | 0.780 | 0.543 | 无 | 0.510 | 0.704 |
| Robometer-4B | 0.937 | 0.559 | 无 | 无 | 无 | 0.543 | 无 | 0.366 | 0.705 |
| Robometer-4B 进度头 | 0.891 | 0.489 | 无 | 无 | 0.933 | 0.543 | 无 | 0.428 | 0.736 |
| Qwen3.5-9B 只答 | 0.873 | 0.454 | 0.330 | 0.199 | 0.737 | 0.543 | 无 | 0.556 | 0.728 |

### rollout · test_unseen 每个留出任务

| 方法 | 任务 | AUC_end | AUC_first | F1@10 | FPR_wrong / 其余失败 |
|---|---|---|---|---|---|
| critic（最终进度） | S1 | 0.333 [0.287, 0.379] | 0.501 [0.460, 0.546] | 0.005 [0.000, 0.015] | 0.000 / 0.000 |
| critic（最终进度） | S2 | 0.276 [0.203, 0.347] | 0.501 [0.495, 0.506] | 0.000 [0.000, 0.000] | 0.006 / 0.000 |
| critic（最终进度） | O1 | 0.537 [0.509, 0.567] | 0.497 [0.488, 0.500] | 0.184 [0.138, 0.227] | 0.000 / 0.005 |
| critic（最终进度） | O2 | 0.516 [0.474, 0.556] | 0.500 [0.500, 0.500] | 0.254 [0.205, 0.304] | 0.015 / 0.042 |
| critic（成功概率头） | S1 | 0.412 [0.353, 0.469] | 0.582 [0.540, 0.631] | 无 | 0.990 / 0.441 |
| critic（成功概率头） | S2 | 0.529 [0.463, 0.592] | 0.422 [0.337, 0.517] | 无 | 0.955 / 0.270 |
| critic（成功概率头） | O1 | 0.410 [0.369, 0.449] | 0.469 [0.424, 0.531] | 无 | 0.998 / 0.271 |
| critic（成功概率头） | O2 | 0.839 [0.808, 0.866] | 0.483 [0.437, 0.525] | 无 | 0.475 / 0.068 |
| critic_s2k | S1 | 0.553 [0.499, 0.608] | 0.543 [0.500, 0.584] | 0.221 [0.159, 0.294] | 0.000 / 0.273 |
| critic_s2k | S2 | 0.552 [0.469, 0.645] | 0.500 [0.500, 0.500] | 0.096 [0.046, 0.153] | 0.013 / 0.000 |
| critic_s2k | O1 | 0.567 [0.512, 0.625] | 0.500 [0.500, 0.500] | 0.483 [0.430, 0.532] | 0.000 / 0.106 |
| critic_s2k | O2 | 0.541 [0.499, 0.585] | 0.500 [0.500, 0.500] | 0.422 [0.357, 0.484] | 0.030 / 0.006 |
| DGAC 价值（最终进度读出） | S1 | 0.435 [0.387, 0.484] | 0.500 [0.500, 0.500] | 0.213 [0.171, 0.253] | 1.000 / 0.410 |
| DGAC 价值（最终进度读出） | S2 | 0.572 [0.543, 0.597] | 0.500 [0.500, 0.500] | 0.118 [0.080, 0.155] | 1.000 / 0.801 |
| DGAC 价值（最终进度读出） | O1 | 0.598 [0.571, 0.622] | 0.500 [0.500, 0.500] | 0.228 [0.182, 0.275] | 0.998 / 0.239 |
| DGAC 价值（最终进度读出） | O2 | 0.725 [0.697, 0.752] | 0.497 [0.490, 0.500] | 0.298 [0.259, 0.333] | 1.000 / 0.240 |
| DGAC 价值（成功概率头） | S1 | 0.535 [0.476, 0.591] | 0.462 [0.411, 0.517] | 无 | 0.864 / 0.118 |
| DGAC 价值（成功概率头） | S2 | 0.644 [0.590, 0.700] | 0.492 [0.407, 0.598] | 无 | 0.917 / 0.116 |
| DGAC 价值（成功概率头） | O1 | 0.329 [0.289, 0.369] | 0.538 [0.502, 0.587] | 无 | 0.993 / 0.122 |
| DGAC 价值（成功概率头） | O2 | 0.703 [0.671, 0.737] | 0.483 [0.434, 0.533] | 无 | 0.924 / 0.166 |
| 进度回归 | S1 | 0.179 [0.138, 0.219] | 0.492 [0.436, 0.534] | 0.603 [0.551, 0.656] | 1.000 / 0.857 |
| 进度回归 | S2 | 0.198 [0.158, 0.246] | 0.456 [0.358, 0.547] | 0.097 [0.065, 0.131] | 1.000 / 0.900 |
| 进度回归 | O1 | 0.284 [0.248, 0.318] | 0.479 [0.425, 0.514] | 0.462 [0.398, 0.525] | 1.000 / 0.340 |
| 进度回归 | O2 | 0.565 [0.525, 0.609] | 0.473 [0.425, 0.508] | 0.431 [0.381, 0.478] | 1.000 / 0.403 |
| SigLIP 余弦 | S1 | 0.491 [0.446, 0.537] | 0.500 [0.500, 0.500] | 0.179 [0.125, 0.228] | 0.796 / 0.447 |
| SigLIP 余弦 | S2 | 0.485 [0.380, 0.598] | 0.500 [0.500, 0.500] | 0.263 [0.197, 0.337] | 0.167 / 0.411 |
| SigLIP 余弦 | O1 | 0.958 [0.948, 0.967] | 0.500 [0.500, 0.500] | 0.404 [0.336, 0.469] | 0.000 / 0.346 |
| SigLIP 余弦 | O2 | 0.877 [0.855, 0.897] | 0.500 [0.500, 0.500] | 0.201 [0.146, 0.260] | 0.000 / 0.227 |
| t/T | S1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.376 [0.319, 0.431] | 1.000 / 1.000 |
| t/T | S2 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.155 [0.107, 0.207] | 1.000 / 1.000 |
| t/T | O1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.407 [0.342, 0.468] | 1.000 / 1.000 |
| t/T | O2 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.182 [0.135, 0.233] | 1.000 / 1.000 |
| Qwen3-VL-8B 只答 | S1 | 0.341 [0.284, 0.401] | 0.456 [0.409, 0.505] | 0.197 [0.145, 0.255] | 0.825 / 0.609 |
| Qwen3-VL-8B 只答 | S2 | 0.514 [0.453, 0.579] | 0.438 [0.345, 0.535] | 0.018 [0.000, 0.038] | 0.750 / 0.315 |
| Qwen3-VL-8B 只答 | O1 | 0.971 [0.959, 0.982] | 0.481 [0.433, 0.529] | 0.195 [0.143, 0.249] | 0.937 / 0.372 |
| Qwen3-VL-8B 只答 | O2 | 0.784 [0.755, 0.816] | 0.535 [0.491, 0.575] | 0.232 [0.148, 0.310] | 0.985 / 0.344 |
| Qwen3-VL-8B 推理 | S1 | 0.482 [0.432, 0.531] | 0.481 [0.431, 0.528] | 0.302 [0.233, 0.369] | 0.854 / 0.665 |
| Qwen3-VL-8B 推理 | S2 | 0.467 [0.388, 0.552] | 0.459 [0.371, 0.552] | 0.091 [0.055, 0.133] | 0.846 / 0.606 |
| Qwen3-VL-8B 推理 | O1 | 0.773 [0.736, 0.809] | 0.493 [0.436, 0.547] | 0.318 [0.250, 0.382] | 0.878 / 0.372 |
| Qwen3-VL-8B 推理 | O2 | 0.721 [0.686, 0.761] | 0.504 [0.448, 0.552] | 0.167 [0.114, 0.219] | 0.833 / 0.351 |
| RoboReward-8B | S1 | 0.634 [0.555, 0.707] | 0.525 [0.464, 0.576] | 无 | 0.019 / 0.043 |
| RoboReward-8B | S2 | 0.668 [0.576, 0.750] | 0.517 [0.416, 0.623] | 无 | 0.795 / 0.357 |
| RoboReward-8B | O1 | 0.822 [0.789, 0.854] | 0.549 [0.508, 0.590] | 无 | 0.782 / 0.351 |
| RoboReward-8B | O2 | 0.567 [0.522, 0.610] | 0.518 [0.476, 0.564] | 无 | 0.970 / 0.419 |
| SOLE-R1-8B | S1 | 0.323 [0.268, 0.381] | 0.500 [0.500, 0.500] | 无 | 0.942 / 0.776 |
| SOLE-R1-8B | S2 | 0.611 [0.531, 0.691] | 0.510 [0.476, 0.553] | 无 | 0.154 / 0.203 |
| SOLE-R1-8B | O1 | 0.986 [0.978, 0.993] | 0.495 [0.487, 0.500] | 无 | 0.005 / 0.287 |
| SOLE-R1-8B | O2 | 0.745 [0.702, 0.787] | 0.522 [0.503, 0.548] | 无 | 0.187 / 0.295 |
| Robometer-4B | S1 | 0.736 [0.697, 0.777] | 0.511 [0.456, 0.561] | 无 | 0.515 / 0.752 |
| Robometer-4B | S2 | 0.450 [0.398, 0.501] | 0.529 [0.407, 0.640] | 无 | 0.968 / 0.373 |
| Robometer-4B | O1 | 0.803 [0.763, 0.840] | 0.497 [0.458, 0.539] | 无 | 0.540 / 0.245 |
| Robometer-4B | O2 | 0.992 [0.986, 0.997] | 0.545 [0.500, 0.585] | 无 | 0.157 / 0.192 |
| Robometer-4B 进度头 | S1 | 0.330 [0.285, 0.378] | 0.522 [0.467, 0.575] | 无 | 0.990 / 0.807 |
| Robometer-4B 进度头 | S2 | 0.364 [0.311, 0.419] | 0.519 [0.391, 0.637] | 无 | 0.994 / 0.598 |
| Robometer-4B 进度头 | O1 | 0.697 [0.650, 0.739] | 0.525 [0.473, 0.575] | 无 | 0.779 / 0.282 |
| Robometer-4B 进度头 | O2 | 0.968 [0.957, 0.979] | 0.450 [0.410, 0.494] | 无 | 0.263 / 0.218 |
| Qwen3.5-9B 只答 | S1 | 0.721 [0.679, 0.767] | 0.504 [0.446, 0.557] | 0.115 [0.076, 0.159] | 0.709 / 0.652 |
| Qwen3.5-9B 只答 | S2 | 0.639 [0.560, 0.713] | 0.526 [0.443, 0.607] | 0.086 [0.041, 0.138] | 0.128 / 0.095 |
| Qwen3.5-9B 只答 | O1 | 0.981 [0.968, 0.991] | 0.495 [0.455, 0.537] | 0.518 [0.460, 0.578] | 0.955 / 0.293 |
| Qwen3.5-9B 只答 | O2 | 0.763 [0.725, 0.804] | 0.475 [0.425, 0.527] | 0.215 [0.154, 0.273] | 0.995 / 0.302 |

### demo_gx · test_unseen

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 误报 | 提前 |
|---|---|---|---|---|---|---|---|
| critic（最终进度） | 0.711 [0.660, 0.765] | 0.533 [0.483, 0.578] | 0.412 [0.373, 0.453] | 0.264 [0.220, 0.304] | 0.939 [0.930, 0.949] | 0.237 | 0.045 |
| critic（成功概率头） | 1.000 [0.998, 1.000] | 0.579 [0.518, 0.634] | 无 | 无 | 无 | 0.217 | 0.843 |
| critic_s2k | 0.759 [0.710, 0.817] | 0.500 [0.500, 0.500] | 0.496 [0.446, 0.551] | 0.250 [0.203, 0.295] | 0.962 [0.958, 0.965] | 0.401 | 0.278 |
| DGAC 价值（最终进度读出） | 0.878 [0.844, 0.909] | 0.516 [0.467, 0.559] | 0.418 [0.378, 0.456] | 0.294 [0.258, 0.331] | 0.973 [0.970, 0.976] | 0.342 | 0.793 |
| DGAC 价值（成功概率头） | 0.995 [0.983, 1.000] | 0.841 [0.803, 0.874] | 无 | 无 | 无 | 0.257 | 0.879 |
| 进度回归 | 0.860 [0.825, 0.895] | 0.023 [0.010, 0.041] | 0.557 [0.513, 0.604] | 0.438 [0.390, 0.484] | 0.980 [0.976, 0.984] | 0.493 | 0.152 |
| SigLIP 余弦 | 0.742 [0.685, 0.791] | 0.500 [0.500, 0.500] | 0.461 [0.408, 0.509] | 0.244 [0.200, 0.290] | 0.978 [0.973, 0.982] | 0.283 | 0.237 |
| t/T | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.917 [0.891, 0.942] | 0.805 [0.768, 0.841] | 0.999 [0.999, 0.999] | 1.000 | 0.000 |
| Qwen3-VL-8B 只答 | 0.710 [0.665, 0.754] | 0.512 [0.449, 0.573] | 0.246 [0.207, 0.287] | 0.112 [0.080, 0.143] | 0.865 [0.853, 0.877] | 0.743 | 0.707 |
| Qwen3-VL-8B 推理 | 0.642 [0.587, 0.693] | 0.601 [0.542, 0.664] | 0.323 [0.274, 0.376] | 0.185 [0.148, 0.226] | 0.739 [0.708, 0.772] | 1.000 | 0.949 |
| RoboReward-8B | 0.581 [0.521, 0.638] | 0.765 [0.711, 0.816] | 无 | 无 | 无 | 0.934 | 0.798 |
| SOLE-R1-8B | 0.733 [0.689, 0.779] | 0.974 [0.962, 0.985] | 无 | 无 | 0.814 [0.797, 0.830] | 0.980 | 0.995 |
| Robometer-4B（可能见过） | 0.786 [0.744, 0.831] | 0.796 [0.760, 0.830] | 无 | 无 | 无 | 0.763 | 0.707 |
| Robometer-4B 进度头（可能见过） | 0.819 [0.776, 0.857] | 0.329 [0.281, 0.382] | 无 | 无 | 0.955 [0.950, 0.960] | 0.770 | 0.747 |
| Qwen3.5-9B 只答 | 0.765 [0.720, 0.807] | 0.596 [0.541, 0.652] | 0.290 [0.241, 0.339] | 0.117 [0.085, 0.154] | 0.737 [0.701, 0.772] | 0.743 | 0.909 |

### demo_gx · test_seen

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 误报 | 提前 |
|---|---|---|---|---|---|---|---|
| critic（最终进度） | 0.968 [0.954, 0.981] | 0.500 [0.500, 0.500] | 0.896 [0.880, 0.911] | 0.760 [0.739, 0.782] | 0.942 [0.938, 0.945] | 0.044 | 0.040 |
| critic（成功概率头） | 1.000 [1.000, 1.000] | 0.923 [0.898, 0.945] | 无 | 无 | 无 | 0.040 | 0.966 |
| critic_s2k | 0.914 [0.890, 0.936] | 0.500 [0.500, 0.500] | 0.800 [0.783, 0.818] | 0.651 [0.627, 0.674] | 0.960 [0.957, 0.962] | 0.257 | 0.199 |
| DGAC 价值（最终进度读出） | 0.985 [0.974, 0.995] | 0.503 [0.500, 0.509] | 0.734 [0.714, 0.753] | 0.535 [0.514, 0.556] | 0.997 [0.996, 0.997] | 0.058 | 0.722 |
| DGAC 价值（成功概率头） | 0.996 [0.987, 1.000] | 0.990 [0.983, 0.996] | 无 | 无 | 无 | 0.053 | 0.943 |
| 进度回归 | 0.891 [0.864, 0.918] | 0.027 [0.016, 0.040] | 0.883 [0.868, 0.898] | 0.779 [0.758, 0.797] | 0.999 [0.998, 0.999] | 0.248 | 0.028 |
| SigLIP 余弦 | 0.808 [0.767, 0.844] | 0.500 [0.500, 0.500] | 0.465 [0.440, 0.489] | 0.305 [0.283, 0.328] | 0.967 [0.963, 0.970] | 0.177 | 0.420 |
| t/T | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.800 [0.784, 0.816] | 0.642 [0.624, 0.660] | 0.999 [0.999, 0.999] | 1.000 | 0.000 |
| Qwen3-VL-8B 只答 | 0.686 [0.643, 0.733] | 0.510 [0.458, 0.564] | 0.315 [0.295, 0.337] | 0.166 [0.149, 0.183] | 0.697 [0.677, 0.718] | 0.664 | 0.744 |
| Qwen3-VL-8B 推理 | 0.735 [0.668, 0.795] | 0.590 [0.516, 0.662] | 0.243 [0.215, 0.269] | 0.126 [0.104, 0.151] | 0.678 [0.653, 0.700] | 0.992 | 0.977 |
| RoboReward-8B | 0.673 [0.626, 0.720] | 0.730 [0.686, 0.773] | 无 | 无 | 无 | 0.650 | 0.693 |
| SOLE-R1-8B | 0.728 [0.685, 0.768] | 0.841 [0.805, 0.872] | 无 | 无 | 0.726 [0.702, 0.751] | 0.805 | 0.949 |
| Robometer-4B | 0.893 [0.866, 0.917] | 0.644 [0.590, 0.692] | 无 | 无 | 无 | 0.606 | 0.818 |
| Robometer-4B 进度头 | 0.859 [0.827, 0.889] | 0.432 [0.386, 0.484] | 无 | 无 | 0.899 [0.884, 0.914] | 0.566 | 0.744 |
| Qwen3.5-9B 只答 | 0.882 [0.853, 0.911] | 0.591 [0.539, 0.642] | 0.248 [0.227, 0.268] | 0.148 [0.130, 0.168] | 0.727 [0.710, 0.744] | 0.735 | 0.909 |

### demo_gx · val

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 误报 | 提前 |
|---|---|---|---|---|---|---|---|
| critic（最终进度） | 0.968 | 0.498 | 0.919 | 0.749 | 0.944 | 0.046 | 0.056 |
| critic（成功概率头） | 0.999 | 0.915 | 无 | 无 | 无 | 0.046 | 0.972 |
| critic_s2k | 0.919 | 0.500 | 0.833 | 0.676 | 0.960 | 0.203 | 0.167 |
| DGAC 价值（最终进度读出） | 0.977 | 0.500 | 0.735 | 0.527 | 0.997 | 0.065 | 0.722 |
| DGAC 价值（成功概率头） | 0.999 | 0.977 | 无 | 无 | 无 | 0.055 | 0.939 |
| 进度回归 | 0.905 | 0.045 | 0.912 | 0.784 | 0.999 | 0.240 | 0.044 |
| SigLIP 余弦 | 0.843 | 0.500 | 0.468 | 0.312 | 0.970 | 0.143 | 0.467 |
| t/T | 0.500 | 0.500 | 0.824 | 0.660 | 0.999 | 1.000 | 0.000 |
| Qwen3-VL-8B 只答 | 0.708 | 0.517 | 0.336 | 0.189 | 0.696 | 0.599 | 0.639 |
| Qwen3-VL-8B 推理 | 0.786 | 0.630 | 0.265 | 0.142 | 0.668 | 1.000 | 0.979 |
| RoboReward-8B | 0.681 | 0.698 | 无 | 无 | 无 | 0.645 | 0.739 |
| SOLE-R1-8B | 0.716 | 0.871 | 无 | 无 | 0.714 | 0.788 | 0.961 |
| Robometer-4B | 0.881 | 0.612 | 无 | 无 | 无 | 0.571 | 0.828 |
| Robometer-4B 进度头 | 0.846 | 0.452 | 无 | 无 | 0.906 | 0.535 | 0.761 |
| Qwen3.5-9B 只答 | 0.892 | 0.607 | 0.266 | 0.145 | 0.738 | 0.733 | 0.861 |

### demo_gx · test_unseen 每个留出任务

| 方法 | 任务 | AUC_end | AUC_first | F1@10 |
|---|---|---|---|---|
| critic（最终进度） | S1 | 0.773 [0.668, 0.877] | 0.556 [0.467, 0.643] | 0.508 [0.451, 0.563] |
| critic（最终进度） | S2 | 0.648 [0.533, 0.759] | 0.490 [0.464, 0.500] | 0.184 [0.118, 0.250] |
| critic（最终进度） | O1 | 0.694 [0.596, 0.795] | 0.500 [0.500, 0.500] | 0.316 [0.222, 0.414] |
| critic（最终进度） | O2 | 0.583 [0.478, 0.700] | 0.500 [0.500, 0.500] | 0.598 [0.509, 0.694] |
| critic（成功概率头） | S1 | 1.000 [1.000, 1.000] | 0.919 [0.854, 0.971] | 无 |
| critic（成功概率头） | S2 | 1.000 [1.000, 1.000] | 0.820 [0.724, 0.909] | 无 |
| critic（成功概率头） | O1 | 1.000 [1.000, 1.000] | 0.740 [0.655, 0.827] | 无 |
| critic（成功概率头） | O2 | 1.000 [1.000, 1.000] | 0.738 [0.602, 0.847] | 无 |
| critic_s2k | S1 | 0.558 [0.439, 0.672] | 0.500 [0.500, 0.500] | 0.660 [0.556, 0.756] |
| critic_s2k | S2 | 0.970 [0.926, 0.999] | 0.500 [0.500, 0.500] | 0.255 [0.160, 0.348] |
| critic_s2k | O1 | 0.651 [0.560, 0.748] | 0.500 [0.500, 0.500] | 0.400 [0.312, 0.491] |
| critic_s2k | O2 | 0.821 [0.724, 0.912] | 0.500 [0.500, 0.500] | 0.630 [0.541, 0.714] |
| DGAC 价值（最终进度读出） | S1 | 0.690 [0.588, 0.788] | 0.500 [0.500, 0.500] | 0.596 [0.525, 0.674] |
| DGAC 价值（最终进度读出） | S2 | 0.734 [0.649, 0.826] | 0.500 [0.500, 0.500] | 0.080 [0.032, 0.133] |
| DGAC 价值（最终进度读出） | O1 | 0.993 [0.975, 1.000] | 0.500 [0.500, 0.500] | 0.606 [0.541, 0.667] |
| DGAC 价值（最终进度读出） | O2 | 0.971 [0.903, 1.000] | 0.500 [0.500, 0.500] | 0.392 [0.335, 0.446] |
| DGAC 价值（成功概率头） | S1 | 0.980 [0.933, 1.000] | 0.973 [0.940, 0.996] | 无 |
| DGAC 价值（成功概率头） | S2 | 1.000 [1.000, 1.000] | 0.977 [0.937, 1.000] | 无 |
| DGAC 价值（成功概率头） | O1 | 1.000 [1.000, 1.000] | 0.860 [0.785, 0.930] | 无 |
| DGAC 价值（成功概率头） | O2 | 1.000 [1.000, 1.000] | 0.913 [0.829, 0.971] | 无 |
| 进度回归 | S1 | 0.826 [0.725, 0.910] | 0.003 [0.000, 0.012] | 0.880 [0.817, 0.935] |
| 进度回归 | S2 | 0.496 [0.365, 0.642] | 0.004 [0.000, 0.013] | 0.060 [0.011, 0.112] |
| 进度回归 | O1 | 0.938 [0.889, 0.974] | 0.048 [0.009, 0.102] | 0.910 [0.847, 0.963] |
| 进度回归 | O2 | 0.988 [0.963, 1.000] | 0.012 [0.000, 0.041] | 0.380 [0.304, 0.462] |
| SigLIP 余弦 | S1 | 0.529 [0.463, 0.603] | 0.500 [0.500, 0.500] | 0.518 [0.420, 0.611] |
| SigLIP 余弦 | S2 | 0.652 [0.516, 0.770] | 0.500 [0.500, 0.500] | 0.390 [0.288, 0.490] |
| SigLIP 余弦 | O1 | 0.844 [0.759, 0.912] | 0.500 [0.500, 0.500] | 0.461 [0.369, 0.545] |
| SigLIP 余弦 | O2 | 0.858 [0.756, 0.941] | 0.500 [0.500, 0.500] | 0.464 [0.359, 0.571] |
| t/T | S1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.960 [0.920, 0.991] |
| t/T | S2 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.880 [0.818, 0.939] |
| t/T | O1 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.960 [0.917, 0.991] |
| t/T | O2 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.870 [0.806, 0.929] |
| Qwen3-VL-8B 只答 | S1 | 0.701 [0.557, 0.833] | 0.329 [0.208, 0.464] | 0.176 [0.108, 0.250] |
| Qwen3-VL-8B 只答 | S2 | 0.305 [0.192, 0.424] | 0.547 [0.406, 0.678] | 0.110 [0.043, 0.184] |
| Qwen3-VL-8B 只答 | O1 | 0.995 [0.984, 1.000] | 0.366 [0.265, 0.472] | 0.276 [0.190, 0.358] |
| Qwen3-VL-8B 只答 | O2 | 0.968 [0.918, 1.000] | 0.487 [0.314, 0.653] | 0.405 [0.315, 0.500] |
| Qwen3-VL-8B 推理 | S1 | 0.727 [0.608, 0.833] | 0.429 [0.287, 0.569] | 0.404 [0.313, 0.497] |
| Qwen3-VL-8B 推理 | S2 | 0.305 [0.193, 0.424] | 0.618 [0.487, 0.744] | 0.123 [0.054, 0.197] |
| Qwen3-VL-8B 推理 | O1 | 0.806 [0.729, 0.874] | 0.510 [0.406, 0.620] | 0.495 [0.389, 0.602] |
| Qwen3-VL-8B 推理 | O2 | 0.772 [0.653, 0.869] | 0.735 [0.593, 0.867] | 0.234 [0.130, 0.341] |
| RoboReward-8B | S1 | 0.520 [0.388, 0.653] | 0.643 [0.489, 0.792] | 无 |
| RoboReward-8B | S2 | 0.717 [0.584, 0.829] | 0.512 [0.362, 0.651] | 无 |
| RoboReward-8B | O1 | 0.631 [0.533, 0.728] | 1.000 [0.998, 1.000] | 无 |
| RoboReward-8B | O2 | 0.908 [0.777, 1.000] | 0.992 [0.974, 1.000] | 无 |
| SOLE-R1-8B | S1 | 0.651 [0.529, 0.769] | 1.000 [1.000, 1.000] | 无 |
| SOLE-R1-8B | S2 | 0.800 [0.687, 0.901] | 0.967 [0.927, 1.000] | 无 |
| SOLE-R1-8B | O1 | 0.977 [0.948, 0.998] | 0.999 [0.997, 1.000] | 无 |
| SOLE-R1-8B | O2 | 0.294 [0.167, 0.420] | 0.937 [0.893, 0.970] | 无 |
| Robometer-4B | S1 | 0.197 [0.092, 0.329] | 0.991 [0.975, 1.000] | 无 |
| Robometer-4B | S2 | 0.681 [0.532, 0.823] | 0.298 [0.195, 0.412] | 无 |
| Robometer-4B | O1 | 0.929 [0.876, 0.969] | 0.974 [0.945, 0.995] | 无 |
| Robometer-4B | O2 | 0.994 [0.978, 1.000] | 1.000 [1.000, 1.000] | 无 |
| Robometer-4B 进度头 | S1 | 0.346 [0.211, 0.483] | 0.310 [0.195, 0.425] | 无 |
| Robometer-4B 进度头 | S2 | 0.729 [0.596, 0.852] | 0.154 [0.070, 0.264] | 无 |
| Robometer-4B 进度头 | O1 | 0.902 [0.837, 0.956] | 0.255 [0.146, 0.364] | 无 |
| Robometer-4B 进度头 | O2 | 1.000 [1.000, 1.000] | 0.004 [0.000, 0.018] | 无 |
| Qwen3.5-9B 只答 | S1 | 0.704 [0.584, 0.821] | 0.541 [0.412, 0.668] | 0.331 [0.233, 0.432] |
| Qwen3.5-9B 只答 | S2 | 0.719 [0.600, 0.830] | 0.787 [0.681, 0.878] | 0.083 [0.019, 0.150] |
| Qwen3.5-9B 只答 | O1 | 0.991 [0.978, 0.999] | 0.517 [0.415, 0.621] | 0.352 [0.250, 0.459] |
| Qwen3.5-9B 只答 | O2 | 0.962 [0.896, 1.000] | 0.546 [0.391, 0.697] | 0.350 [0.253, 0.455] |

### branch · test_unseen

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 分叉排序 | AUC_end（success_any） | 误报 | 提前 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B 只答 | 0.292 [0.256, 0.330] | 0.481 [0.440, 0.523] | 无 | 无 | 无 | 0.343 [0.309, 0.374] | 0.283 [0.248, 0.320] | 1.000 | 无 |
| Qwen3-VL-8B 推理 | 0.421 [0.385, 0.454] | 0.495 [0.454, 0.536] | 无 | 无 | 无 | 0.422 [0.390, 0.455] | 0.428 [0.393, 0.460] | 0.155 | 无 |
| RoboReward-8B | 0.642 [0.601, 0.683] | 0.495 [0.449, 0.539] | 无 | 无 | 无 | 0.673 [0.643, 0.704] | 0.648 [0.603, 0.692] | 0.560 | 无 |
| SOLE-R1-8B | 0.623 [0.590, 0.655] | 0.505 [0.471, 0.538] | 无 | 无 | 无 | 0.631 [0.602, 0.657] | 0.632 [0.599, 0.665] | 0.385 | 无 |
| Robometer-4B（可能见过） | 0.755 [0.718, 0.791] | 0.504 [0.459, 0.549] | 无 | 无 | 无 | 0.754 [0.723, 0.783] | 0.777 [0.741, 0.813] | 0.390 | 无 |
| Robometer-4B 进度头（可能见过） | 0.757 [0.720, 0.792] | 0.479 [0.436, 0.522] | 无 | 无 | 无 | 0.752 [0.721, 0.782] | 0.776 [0.739, 0.811] | 0.479 | 无 |
| Qwen3.5-9B 只答 | 0.436 [0.400, 0.471] | 0.499 [0.464, 0.534] | 无 | 无 | 无 | 0.513 [0.482, 0.544] | 0.448 [0.408, 0.485] | 1.000 | 无 |

### branch · test_seen

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 分叉排序 | AUC_end（success_any） | 误报 | 提前 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B 只答 | 0.246 [0.197, 0.302] | 0.462 [0.393, 0.533] | 无 | 无 | 无 | 0.323 [0.269, 0.378] | 0.232 [0.184, 0.284] | 1.000 | 无 |
| Qwen3-VL-8B 推理 | 0.442 [0.370, 0.504] | 0.539 [0.460, 0.623] | 无 | 无 | 无 | 0.493 [0.400, 0.578] | 0.436 [0.369, 0.501] | 0.189 | 无 |
| RoboReward-8B | 0.592 [0.521, 0.660] | 0.578 [0.502, 0.651] | 无 | 无 | 无 | 0.649 [0.597, 0.706] | 0.612 [0.536, 0.683] | 0.534 | 无 |
| SOLE-R1-8B | 0.665 [0.604, 0.720] | 0.514 [0.458, 0.565] | 无 | 无 | 无 | 0.682 [0.639, 0.726] | 0.664 [0.598, 0.725] | 0.374 | 无 |
| Robometer-4B | 0.786 [0.743, 0.826] | 0.512 [0.435, 0.584] | 无 | 无 | 无 | 0.736 [0.694, 0.779] | 0.827 [0.788, 0.864] | 0.258 | 无 |
| Robometer-4B 进度头 | 0.785 [0.742, 0.826] | 0.441 [0.363, 0.518] | 无 | 无 | 无 | 0.740 [0.699, 0.785] | 0.823 [0.784, 0.862] | 0.333 | 无 |
| Qwen3.5-9B 只答 | 0.390 [0.340, 0.446] | 0.521 [0.465, 0.580] | 无 | 无 | 无 | 0.471 [0.421, 0.525] | 0.394 [0.336, 0.455] | 1.000 | 无 |

### branch · val

| 方法 | AUC_end | AUC_first | F1@10 | F1@5 | ρ | 分叉排序 | AUC_end（success_any） | 误报 | 提前 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B 只答 | 0.291 | 0.458 | 无 | 无 | 无 | 0.402 | 0.264 | 1.000 | 无 |
| Qwen3-VL-8B 推理 | 0.408 | 0.491 | 无 | 无 | 无 | 0.504 | 0.396 | 0.127 | 无 |
| RoboReward-8B | 0.643 | 0.563 | 无 | 无 | 无 | 0.636 | 0.663 | 0.418 | 无 |
| SOLE-R1-8B | 0.655 | 0.485 | 无 | 无 | 无 | 0.671 | 0.663 | 0.315 | 无 |
| Robometer-4B | 0.801 | 0.466 | 无 | 无 | 无 | 0.740 | 0.821 | 0.215 | 无 |
| Robometer-4B 进度头 | 0.803 | 0.423 | 无 | 无 | 无 | 0.730 | 0.822 | 0.270 | 无 |
| Qwen3.5-9B 只答 | 0.397 | 0.502 | 无 | 无 | 无 | 0.513 | 0.382 | 1.000 | 无 |

### branch · test_unseen 每个留出任务

| 方法 | 任务 | AUC_end | AUC_first | F1@10 |
|---|---|---|---|---|
| Qwen3-VL-8B 只答 | S1 | 0.332 [0.277, 0.387] | 0.497 [0.439, 0.563] | 无 |
| Qwen3-VL-8B 只答 | S2 | 0.250 [0.205, 0.292] | 0.501 [0.443, 0.556] | 无 |
| Qwen3-VL-8B 推理 | S1 | 0.448 [0.397, 0.498] | 0.491 [0.435, 0.550] | 无 |
| Qwen3-VL-8B 推理 | S2 | 0.400 [0.357, 0.444] | 0.477 [0.421, 0.537] | 无 |
| RoboReward-8B | S1 | 0.685 [0.620, 0.744] | 0.514 [0.445, 0.579] | 无 |
| RoboReward-8B | S2 | 0.611 [0.559, 0.666] | 0.534 [0.480, 0.587] | 无 |
| SOLE-R1-8B | S1 | 0.622 [0.575, 0.665] | 0.487 [0.429, 0.543] | 无 |
| SOLE-R1-8B | S2 | 0.626 [0.582, 0.668] | 0.503 [0.477, 0.530] | 无 |
| Robometer-4B | S1 | 0.792 [0.740, 0.842] | 0.527 [0.465, 0.599] | 无 |
| Robometer-4B | S2 | 0.723 [0.679, 0.767] | 0.497 [0.438, 0.554] | 无 |
| Robometer-4B 进度头 | S1 | 0.800 [0.747, 0.846] | 0.475 [0.407, 0.546] | 无 |
| Robometer-4B 进度头 | S2 | 0.713 [0.667, 0.758] | 0.517 [0.461, 0.574] | 无 |
| Qwen3.5-9B 只答 | S1 | 0.438 [0.390, 0.484] | 0.510 [0.463, 0.566] | 无 |
| Qwen3.5-9B 只答 | S2 | 0.446 [0.404, 0.494] | 0.488 [0.438, 0.533] | 无 |

### branch · critic 和基线（引用）

critic 没有存逐条续写的分数，这里直接引用 `critic/outputs/eval/metrics.json`（d5f44，12-02）：Minhao 续写的 AUC 用的是 `success_any`（对应本表 `branch` 的 AUC_end（success_any）一列），分叉排序用的是动作块（事前预测），VLM 的分叉排序看的是续写画面（事后）。不做成对比较。

| 方法 | 划分 | AUC（最终进度） | AUC（成功概率头） | 分叉排序（动作块） | 分叉排序（成功概率头） |
|---|---|---|---|---|---|
| critic | unseen | 0.814 [0.797, 0.833] | 0.939 [0.927, 0.951] | 0.658 [0.614, 0.703] | 0.606 [0.559, 0.653] |
| critic | seen | 0.808 [0.778, 0.839] | 0.970 [0.956, 0.982] | 0.672 [0.598, 0.745] | 0.663 [0.585, 0.744] |
| critic_s2k | unseen | 0.800 [0.781, 0.819] | 0.957 [0.949, 0.965] | 0.614 [0.568, 0.660] | 0.646 [0.602, 0.690] |
| critic_s2k | seen | 0.692 [0.658, 0.730] | 0.980 [0.971, 0.987] | 0.670 [0.596, 0.745] | 0.659 [0.581, 0.740] |
| value_dgac | unseen | 0.856 [0.841, 0.872] | 0.943 [0.930, 0.955] | 0.612 [0.567, 0.657] | 无 |
| value_dgac | seen | 0.954 [0.938, 0.968] | 0.961 [0.943, 0.976] | 0.649 [0.570, 0.725] | 无 |
| progress_reg | unseen | 0.809 [0.787, 0.828] | 无 | 0.412 [0.370, 0.452] | 无 |
| progress_reg | seen | 0.796 [0.765, 0.826] | 无 | 0.504 [0.429, 0.574] | 无 |
| siglip_cos | unseen | 0.714 [0.690, 0.738] | 无 | 0.500 [0.500, 0.500] | 无 |
| siglip_cos | seen | 0.825 [0.793, 0.855] | 无 | 0.500 [0.500, 0.500] | 无 |
| time | unseen | 无 | 无 | 0.500 [0.500, 0.500] | 无 |
| time | seen | 无 | 无 | 0.500 [0.500, 0.500] | 无 |

### 3.y GVL（Qwen3-VL-8B，16 帧打乱顺序，逐帧进度）

只有 test_unseen 的 `gvl` 查询（第 3.4 节），没有 val，只作描述，不进第 6 节的选择。

| 集合 | 指标 | 值 [95% 区间] | 回合 | 查询 | 最后一帧缺失 |
|---|---|---|---|---|---|
| demo_gx | ρ（成功示范，逐回合 Spearman 的平均） | 0.615 [0.586, 0.644] | 182 | 198 | 0 |
| rollout | 最终进度的 AUC（成功对失败） | 0.786 [0.767, 0.804] | — | 2400 | 0 |
| rollout | ρ（成功回合） | 0.643 | 610 | 2400 | 0 |

### 3.x 读不出分数的比例

推理模式没有 `<answer>` 或回答被截断的记 0.5；SOLE-R1 没有可解析的 `<answer>`、GVL 缺帧的记为缺失。

| 方法 | 查询文件 | 查询 | 出错 | 比例 | 类型 |
|---|---|---|---|---|---|
| Qwen3-VL-8B 推理 | branch_test_seen_done | 720 | 13 | 1.81% | no_answer 13 |
| Qwen3-VL-8B 推理 | branch_test_unseen_done | 3600 | 13 | 0.36% | no_answer 13 |
| Qwen3-VL-8B 推理 | branch_val_done | 720 | 4 | 0.56% | no_answer 4 |
| Qwen3-VL-8B 推理 | demo_gx_test_seen_done | 7610 | 155 | 2.04% | no_answer 148, truncated 7 |
| Qwen3-VL-8B 推理 | demo_gx_test_seen_sub | 27803 | 1162 | 4.18% | truncated 78, no_answer 1084 |
| Qwen3-VL-8B 推理 | demo_gx_test_unseen_done | 9370 | 85 | 0.91% | no_answer 85 |
| Qwen3-VL-8B 推理 | demo_gx_test_unseen_sub | 10734 | 412 | 3.84% | no_answer 384, truncated 28 |
| Qwen3-VL-8B 推理 | demo_gx_val_done | 7369 | 154 | 2.09% | no_answer 149, truncated 5 |
| Qwen3-VL-8B 推理 | demo_gx_val_sub | 27206 | 1150 | 4.23% | no_answer 1098, truncated 52 |
| Qwen3-VL-8B 推理 | rollout_test_seen_done | 16653 | 311 | 1.87% | no_answer 293, truncated 18 |
| Qwen3-VL-8B 推理 | rollout_test_seen_sub | 23529 | 1046 | 4.45% | no_answer 1013, truncated 33 |
| Qwen3-VL-8B 推理 | rollout_test_unseen_done | 58010 | 508 | 0.88% | no_answer 492, truncated 16 |
| Qwen3-VL-8B 推理 | rollout_test_unseen_sub | 67086 | 3328 | 4.96% | truncated 73, no_answer 3255 |
| Qwen3-VL-8B 推理 | rollout_val_done | 16772 | 344 | 2.05% | no_answer 333, truncated 11 |
| Qwen3-VL-8B 推理 | rollout_val_sub | 22958 | 1069 | 4.66% | no_answer 1039, truncated 30 |
| Qwen3.5-9B 只答 | rollout_val_done | 33415 | 1 | 0.00% | no_yes_no 1 |

## 4 奖励模型的训练数据里有没有 LIBERO

证据都记在 `outputs/m3/reward_model_data.json`（`code/scripts/reward_model_data.py`：hf-mirror 的数据集 API、本地的模型卡、Robometer 代码里的训练集列表、SOLE-R1 的代码仓库）。

- **RoboReward-8B**（`teetone/RoboReward-8B` 3a185b4）：数据集 `teetone/RoboReward`（469b9af）的说明写明来自真实机器人数据 Open X-Embodiment 和 RoboArena，另外造了负例和差一点成功的回合；54,140 个文件（mp4 54,135 个）的文件名里含 LIBERO 的有 0 个；模型卡没有提到 LIBERO。判断：没有 LIBERO。
- **SOLE-R1-8B**（`Philip-MIT/SOLE-R1-8B` 4b322fb）：模型卡说训练数据是机器人任务进度样本，加上 SSR-CoT、SpatialVLM、Spot-the-diff、Embodied CoT、RoboVQA、Robo2VLM-Reasoning 等通用空间和时序推理数据；数据集 `Philip-MIT/sole_training_data`（ca5c72f）约 2.2 TB、3,759 个 arrow 分片，文件名里含 LIBERO 的有 0 个；代码仓库 `sole-r1-model`（1c4f3f8，162 个文件）和 `rewardgen`（46179e8，169 个文件）里提到 LIBERO 的文件分别有 0 个和 0 个，示例视频（19 段）都是 robosuite。arrow 分片的内容没有逐条检查。判断：说明里没有 LIBERO，不能完全排除。
- **Robometer-4B**（`robometer/Robometer-4B` beef63b）：检查点的 `config.yaml` 写的训练集是 `rbm-1m-id`；robometer 代码（352d160，`robometer/data/dataset_category.py` 的 `DATASET_MAP`）里它的 57 个来源中有 7 个是 LIBERO：`abraranwar_libero_rfm_libero256_10`, `abraranwar_libero_rfm_libero256_object`, `abraranwar_libero_rfm_libero256_spatial`, `abraranwar_libero_rfm_libero256_goal`, `ykorkmaz_libero_failure_rfm_libero_10_failure`, `ykorkmaz_libero_failure_rfm_libero_object_failure`, `ykorkmaz_libero_failure_rfm_libero_spatial_failure`，包括 S1、S2、O1、O2 所在套件（Spatial、Object）的示范和失败回合。判断：有 LIBERO，没见过的任务上的数标“可能见过”。

## 5 第 6 节里只用到 A 的方法的比较

差 = 前者 − 后者，成对 bootstrap（同一组簇重采样）；“高于 / 低于”：|差| ≥ 0.05 且区间不含 0；“没有明显差别”：|差| < 0.02 且区间含 0；其他“不确定”。没有某项指标写“无”。合并报告（B）用同样的规则覆盖全部方法。

- critic 的读法按 `rollout` val 的 AUC_end 选：critic（最终进度） 0.490, critic（成功概率头） 0.799 → **critic（成功概率头）**。
- 零样本方法 `rollout` val 的 AUC_end：Qwen3-VL-8B 只答 0.855, Qwen3-VL-8B 推理 0.810, RoboReward-8B 0.754, SOLE-R1-8B 0.747, Robometer-4B 0.937, Qwen3.5-9B 只答 0.873 → 最高 **Robometer-4B**（训练数据含 LIBERO，没见过的任务上的数标“可能见过”，第 4 节）。
- 有 `sub` 的零样本方法 `demo_gx` val 的 F1@10：Qwen3-VL-8B 只答 0.336, Qwen3-VL-8B 推理 0.265, Qwen3.5-9B 只答 0.266 → 最高 **Qwen3-VL-8B 只答**。

| 问题 | 比较 | 指标 | 差 | 95% 区间 | 结论 |
|---|---|---|---|---|---|
| 问题 1 | Robometer-4B − critic（成功概率头） | rollout unseen AUC_end | 0.327 | [0.298, 0.354] | 高于 |
| 问题 1 | Robometer-4B − critic（成功概率头） | demo_gx unseen AUC_end | -0.213 | [-0.258, -0.168] | 低于 |
| 问题 1（补充，不属于第 6 节的规则） | Qwen3.5-9B 只答 − critic（成功概率头） | rollout unseen AUC_end | 0.252 | [0.221, 0.281] | 高于 |
| 问题 1（补充，不属于第 6 节的规则） | Qwen3.5-9B 只答 − critic（成功概率头） | demo_gx unseen AUC_end | -0.235 | [-0.283, -0.192] | 低于 |
| 问题 1 | Qwen3-VL-8B 只答 − critic（边界读出） | demo_gx unseen F1@10 | -0.166 | [-0.216, -0.114] | 低于 |
| 问题 1 | Qwen3-VL-8B 只答 − critic（边界读出） | rollout unseen F1@10 | 0.050 | [0.018, 0.083] | 高于 |

问题 2（来源）：`demo_gx` 和 `rollout` 的 unseen AUC_end 并排；来源线索 = `demo_gx` unseen |AUC_first − 0.5| ≥ 0.1 且区间不含 0.5。`rollout` 的 AUC_first 反映初始状态难不难，和“初始状态先验”的 AUC 对照。

| 方法 | demo_gx AUC_end | rollout AUC_end | demo_gx AUC_first | 来源线索 | rollout AUC_first | 初始状态先验 AUC |
|---|---|---|---|---|---|---|
| critic（最终进度） | 0.711 [0.660, 0.765] | 0.536 [0.512, 0.559] | 0.533 [0.483, 0.578] | 没有 | 0.481 [0.458, 0.504] | 0.607 [0.569, 0.637] |
| critic（成功概率头） | 1.000 [0.998, 1.000] | 0.556 [0.533, 0.579] | 0.579 [0.518, 0.634] | 没有 | 0.432 [0.404, 0.462] | 0.607 [0.569, 0.637] |
| critic_s2k | 0.759 [0.710, 0.817] | 0.582 [0.555, 0.610] | 0.500 [0.500, 0.500] | 没有 | 0.550 [0.530, 0.567] | 0.607 [0.569, 0.637] |
| DGAC 价值（最终进度读出） | 0.878 [0.844, 0.909] | 0.549 [0.529, 0.571] | 0.516 [0.467, 0.559] | 没有 | 0.431 [0.415, 0.448] | 0.607 [0.569, 0.637] |
| DGAC 价值（成功概率头） | 0.995 [0.983, 1.000] | 0.543 [0.519, 0.568] | 0.841 [0.803, 0.874] | 有 | 0.418 [0.388, 0.450] | 0.607 [0.569, 0.637] |
| 进度回归 | 0.860 [0.825, 0.895] | 0.357 [0.337, 0.378] | 0.023 [0.010, 0.041] | 有 | 0.430 [0.404, 0.455] | 0.607 [0.569, 0.637] |
| SigLIP 余弦 | 0.742 [0.685, 0.791] | 0.793 [0.778, 0.809] | 0.500 [0.500, 0.500] | 没有 | 0.500 [0.500, 0.500] | 0.607 [0.569, 0.637] |
| t/T | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 没有 | 0.500 [0.500, 0.500] | 0.607 [0.569, 0.637] |
| Qwen3-VL-8B 只答 | 0.710 [0.665, 0.754] | 0.702 [0.678, 0.726] | 0.512 [0.449, 0.573] | 没有 | 0.547 [0.521, 0.573] | 0.607 [0.569, 0.637] |
| Qwen3-VL-8B 推理 | 0.642 [0.587, 0.693] | 0.664 [0.641, 0.687] | 0.601 [0.542, 0.664] | 有 | 0.517 [0.486, 0.547] | 0.607 [0.569, 0.637] |
| RoboReward-8B | 0.581 [0.521, 0.638] | 0.583 [0.554, 0.611] | 0.765 [0.711, 0.816] | 有 | 0.528 [0.504, 0.554] | 0.607 [0.569, 0.637] |
| SOLE-R1-8B | 0.733 [0.689, 0.779] | 0.776 [0.755, 0.797] | 0.974 [0.962, 0.985] | 有 | 0.506 [0.495, 0.521] | 0.607 [0.569, 0.637] |
| Robometer-4B | 0.786 [0.744, 0.831] | 0.883 [0.869, 0.897] | 0.796 [0.760, 0.830] | 有 | 0.384 [0.358, 0.410] | 0.607 [0.569, 0.637] |
| Robometer-4B 进度头 | 0.819 [0.776, 0.857] | 0.752 [0.734, 0.769] | 0.329 [0.281, 0.382] | 有 | 0.571 [0.543, 0.600] | 0.607 [0.569, 0.637] |
| Qwen3.5-9B 只答 | 0.765 [0.720, 0.807] | 0.808 [0.787, 0.829] | 0.596 [0.541, 0.652] | 没有 | 0.526 [0.499, 0.555] | 0.607 [0.569, 0.637] |

问题 5（抓错物体，`rollout` test_unseen）：θ_done 在 `rollout` val 上按平衡准确率选；“会被抓错物体骗” = FPR_wrong 比其余失败高 10 个百分点以上且差的区间不含 0。

| 方法 | FPR_wrong | 其余失败 | 差 | 95% 区间 | 判断 | θ_done |
|---|---|---|---|---|---|---|
| critic（最终进度） | 0.005 | 0.016 | -0.011 | [-0.023, -0.001] | 否 | 1.000 |
| critic（成功概率头） | 0.872 | 0.232 | 0.640 | [0.601, 0.680] | 会被抓错物体骗 | 0.830 |
| critic_s2k | 0.009 | 0.073 | -0.064 | [-0.084, -0.044] | 否 | 1.000 |
| DGAC 价值（最终进度读出） | 0.999 | 0.421 | 0.578 | [0.545, 0.608] | 会被抓错物体骗 | 0.944 |
| DGAC 价值（成功概率头） | 0.949 | 0.135 | 0.814 | [0.787, 0.840] | 会被抓错物体骗 | 0.875 |
| 进度回归 | 1.000 | 0.605 | 0.395 | [0.367, 0.426] | 会被抓错物体骗 | 0.856 |
| SigLIP 余弦 | 0.122 | 0.341 | -0.218 | [-0.258, -0.182] | 否 | 0.461 |
| t/T | 1.000 | 1.000 | 0.000 | [0.000, 0.000] | 否 | 1.000 |
| Qwen3-VL-8B 只答 | 0.901 | 0.390 | 0.512 | [0.477, 0.547] | 会被抓错物体骗 | 0.017 |
| Qwen3-VL-8B 推理 | 0.860 | 0.480 | 0.380 | [0.339, 0.420] | 会被抓错物体骗 | 0.000 |
| RoboReward-8B | 0.737 | 0.321 | 0.417 | [0.373, 0.457] | 会被抓错物体骗 | 3.168 |
| SOLE-R1-8B | 0.181 | 0.355 | -0.174 | [-0.214, -0.133] | 否 | 50.000 |
| Robometer-4B | 0.527 | 0.352 | 0.175 | [0.127, 0.221] | 会被抓错物体骗 | 0.727 |
| Robometer-4B 进度头 | 0.726 | 0.439 | 0.287 | [0.244, 0.329] | 会被抓错物体骗 | 0.807 |
| Qwen3.5-9B 只答 | 0.789 | 0.307 | 0.482 | [0.442, 0.523] | 会被抓错物体骗 | 0.042 |

问题 6（E1.3：`demo_gx` unseen F1@10 ≥ 0.7 且 `rollout` unseen AUC_end ≥ 0.8，点估计）：

| 方法 | demo_gx F1@10 | rollout AUC_end | E1.3 |
|---|---|---|---|
| critic（最终进度） | 0.412 | 0.536 | 没有达到 |
| critic_s2k | 0.496 | 0.582 | 没有达到 |
| DGAC 价值（最终进度读出） | 0.418 | 0.549 | 没有达到 |
| 进度回归 | 0.557 | 0.357 | 没有达到 |
| SigLIP 余弦 | 0.461 | 0.793 | 没有达到 |
| t/T | 0.917 | 0.500 | 没有达到 |
| Qwen3-VL-8B 只答 | 0.246 | 0.702 | 没有达到 |
| Qwen3-VL-8B 推理 | 0.323 | 0.664 | 没有达到 |
| Qwen3.5-9B 只答 | 0.290 | 0.808 | 没有达到 |

## 6 rollout test_unseen 的 ROC

![roc](figures/roc_rollout_unseen.png)

## 7 局限

- 新回合只来自 B 侧三个策略（b32、b36、b0）在 36 个训练任务和 4 个留出任务上的回合；`rollout` 的 unseen 只有 S1、S2、O1、O2 四个任务。
- Minhao 的渲染器和 HDF5、新回合不同（机械臂颜色），`branch` 上的数混着渲染差异。
- 三个奖励模型只用 `done` 查询里的俯视帧（RoboReward 是单视角视频模型，SOLE-R1 用它“第一帧 / 当前帧”的模板，只看查询的第一帧和最后一帧；Robometer 用俯视帧序列），没有用腕部画面；Qwen3-VL 系列用全部 8 帧加腕部。
- Robometer-4B 的训练集含 LIBERO 的四个套件，没见过的任务上的数标“可能见过”；SOLE-R1 的 2 TB 训练数据没有逐条查。
- 推理模式（`zs_qwen3vl8b_cot`）按第 3.4 节的规则，val 和 test_seen 只做了一半的回合（每个任务按回合编号的 sha256 排序取前一半），test_unseen 是全部。
- critic 在 `branch` 上的数直接引用它自己的 `metrics.json`（`success_any` 标签、动作块的分叉排序），不和 VLM 做成对比较。
- critic 在 `rollout` 上的画面是 256 缩到 128 的 vc 画面，和它训练时的 128 渲染不完全一样（核对：SigLIP 余弦约 0.99），没有特征校正。

## 8 运行中发现并修过的问题

第 2 节规定看到结果以后只修 bug，修过的写进报告。下面前两条是程序崩溃，发生时这个方法还没有任何 val 或测试分数（零条预测）；修过以后，这个方法照原来的顺序从 val 开始重跑一次（`code/scripts/m3_chain2.sh`，`logs/m3/chain2.log`）。查询、提示词、读出和判定规则都没有改。

| 方法 | 失败的运行 | 查询文件 | worker 退出码 | 写出的预测 |
|---|---|---|---|---|
| Robometer-4B | outputs/predictions/_runs/zs_robometer_failed_20261207_1853/run_20261207_185709.meta.json | demo_gx_val_done, branch_val_done, rollout_val_done | 1 1 1 1 1 1 1 1 | 0 |
| Robometer-4B | outputs/predictions/_runs/zs_robometer_failed_20261207_1853/run_20261207_190012.meta.json | demo_gx_test_unseen_done, rollout_test_unseen_done, branch_test_unseen_done, demo_gx_test_seen_done, rollout_test_seen_done, branch_test_seen_done | 1 1 1 1 1 1 1 1 | 0 |
| Qwen3.5-9B（吞吐测试） | outputs/predictions/_runs/zs_qwen35_9b_speed_failed_20261207_1904/ | demo_gx_val_done | 引擎退出（EngineDeadError） | 0 |

- **Robometer-4B**（2026-12-07 18:53–19:00，`logs/m3/chain.log`）：RBM 把一个批次里每条轨迹的逐帧头输出 `torch.stack` 在一起（`robometer/models/rbm.py` 的 `_apply_heads_to_hidden_states`），`done` 查询的帧数从 2 到 8 不等，混在一个批次里就报 `stack expects each tensor to be equal size`，8 个 worker 在第一批就退出。`m3_chain.sh` 的门槛按“读不出的比例”判断，零条预测算成 0%，所以没有拦住，测试也照样崩了。修法：`run_robometer.py` 按帧数分批（d598770），单条轨迹的输入不变；`m3_chain2.sh` 的门槛改成最新一次运行的 worker 全部退出码 0、val 查询全部有分数。原来按空吞吐算出的 f（`estimate_zs_robometer.json`）作废，移到失败目录里，重跑 val 后重新估计。
- **Qwen3.5-9B**（19:04–19:07，吞吐测试）：vLLM 0.19.1 给它的 gated delta net 层运行时编译 FlashInfer 的 prefill 核，用的是系统的 nvcc 11.8，不支持 `-std=c++20`，引擎退出，`m3_chain.sh` 记成“跳过”。修法：`run_vlm.py` 给这个模型传 vLLM 自己的开关 `gdn_prefill_backend="triton"`（d598770，用 vLLM 自带的 Triton/FLA 实现），其余方法不变。
- **Robometer-4B 的速度**（19:25–19:34，不影响分数）：8 个 worker 同时跑时每卡只有约 2.5 条/秒，机器负载约 300（180 核），是每个进程的 torch 默认每核一个线程、互相抢 CPU。`run_robometer.py` 改成每个 worker 16 个线程（3c5dbcb），重启后 val 从已写的分片续跑（同一个模型、同样的输入），每卡约 11 条/秒。

