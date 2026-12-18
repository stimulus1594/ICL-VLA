# D 本机观测补充

原版任务哈希：1cf962c22e7b4caabda338a6488f86274e911c4ab501e9538c87c32bbcabcbe9。

复制发布源码到 source_v2/，保持 failure_history_mechanism/、failure_history_45/、failure_history_switch/ 相邻。仅 D/gain.py 与 D/score.py 改动；原仓库只读。

1. 对首试与每次重规划以 perf_counter 记录阻塞到 NumPy 输出完成的实际推理时间；双次分支分别记录 E/H 时间与整次规划时间。时间不参与控制或随机流。
2. 保存首试命令与状态、fit25 的 25 状态/24 命令前缀，以及每次规划完整七维原动作。记录 E/H 随机流前后哈希，要求双次计算只推进一次随机流。规划输入哈希含原始语言。
3. 计分补充七维变换、z/姿态/夹爪保持及首块完整动作核对。跨卡比较仅排除计时字段，其他原数据全部精确比较。

不改变任务、初态、种子、模型、分支、15° 上限、符号或统计。gain_v1 只含原版预检，gain_v2 重新 plan/check8/pilot 后正式运行；不混合版本。

精确补丁见 instrumentation.patch。
