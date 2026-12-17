# B 角色阶段报告：纯视频配对与跨视角数据

B 已完成资源核验和真实数据适配，尚未宣称联合模型成功率。

## 资源与划分

- LIBERO-Ego：2,000/2,000 个预提取帧包通过检查，使用 `round(linspace(0,n-1,16))` 和 `resize_with_pad`，RGB 张量为 `uint8 [16,224,224,3]`。
- 训练任务 36 个、训练人手视频 1,800 条；S1/S2/O1/O2 四个留出任务 200 条。留出任务不进入 `pairs.jsonl` 训练/开发行。
- 机器人 LeRobot 1,693 条 episode 目录可读；每个配对使用独立机器人 support episode 与 target episode，support 与 target episode 不相同。

## 配对结果

- r0：16 条真实小样，覆盖 Libero-10、Object、Goal、Spatial。
- r1：1,516 条配对，train 1,225、dev 291，覆盖 36 个训练任务。每行保留人手 RGB support、机器人 RGB support、机器人 target、有限动作 mask、内容指纹和困难负例键。
- 静态 BDDL 场景匹配产生 428 个同场景困难负例候选；没有足够的初始帧/状态等价证据，因此 `strict_pair=0`，没有伪造严格同场景对。

## 接口与泄漏检查

`adapter.py` 的 `video()` 只返回 RGB，`target()` 只返回当前 top/wrist/state、有限 `[H,7]` 动作和 `step_mask`，`support()` 只返回 RGB。适配器不导入模型，不向模型传递任务文本、ID、文件名或来源标签。3 个 adapter 测试、契约测试 3/3、联合软件测试 6/6 通过。

## 纯视频闭环

`video_eval.py` 已实现 correct/wrong/blank 三条件、两种来源、相同初态和独立支持哈希的闭环入口。A 的 `candidate-dev1` 树可冷加载，但不是最终候选；开发 smoke 在首个 JAX 联合编译阶段中断，未生成任何成功率。正式结果文件保持缺失，待 `candidate-final1` 发布后运行，不填零。

## 交接

- `pairs-r0-final.json`：小样快照。
- `pairs-r1-final.json`：完整数据快照。
- r1 tree hash：`48a17aa3538216ee99c3052b93d8117cf0e5a9f86dbe06aaaeb50e8e417fdcc1`。
- 评测阻塞在 A 的最终联合候选；数据与适配器已经可交接。
