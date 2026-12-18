# 联调约定 · 版本 JV-1222-v1

本文件固定语义。角色输出的 manifest.json 记录 schema、contract、生成代码 SHA、输入清单 SHA、行数、缺失数、测试记录和创建时间。共享路径用 ZW_ROOT 相对路径。开发和正式数据不可混用。完整训练与推理适配由 A 在本机实现，各角色用同一快照联调。

## 一、模型接口

- `load(bundle)` 只加载 A 发布的一份完整参数树和配套非模型资源。所有任务使用同一常驻策略。输入文件不包含演示状态、动作、文字和 ID。
- `set_demo(rgb)` 接收解码后的单个 RGB 视频帧序列，不接收来源、路径、任务或标签。固定预处理到 [T,224,224,3] uint8，再用 [runtime.pixels](runtime.py) 取包含首尾的 16 帧。不从文件名猜目标。一次输入一个来源，两个模态在评测时分别执行。
- `inspect_demo()` 返回 1–4 段预测，含 1 起始序号、预测动作名、开始结束时间和置信度。视频时间按归一化位置映回原时间轴。只有选择动作接口可接受简短操作名称或序号。最后一段可包括释放后等待。
- `act(top,wrist,state,request=None)` 每 5 步返回原 7 维动作及当前阶段分布、对应视频区间、选择、ready/done 和状态码。无请求走 AUTO。指定请求用 [runtime.resolve](runtime.py)，只匹配已预测的动作名，重复时需序号。禁止把指定请求扩写为完整任务指令。不能按真实标签路由。对 INVALID、NOT_READY、CHECK 和 DONE 不下发下一段动作；CHECK 需要下一次真实采样复核。已准备好才执行，监测到完成即停，不越过目标继续。AUTO 的结束由评测器独立判断。
- `end_attempt(failed)` 内部仅保存这一场景策略实际发出的命令以及当时已观测的本体状态。下次同场景重试可以保留。更换视频、任务或场景后清空。AUTO 首试和基线用相同的空缓冲。失败布尔值决定是否进入第二次尝试，不进策略特征。不得直接从外部文件加载最佳历史。

## 二、B/C/D → A 的训练接口

B/C/D 的每份 r0、r1 交付内含只读 `adapter.py`，导出 `open_dataset(zw_root, manifest_path)` 获取一个对象，及 schema、最小样本和不访问留出任务的测试。适配器的 Python 模块名称由 A 以角色命名加载，避免同名 import。A 负责拼 batch 和 RNG。数据适配器返回 NumPy 数组，禁止在 DataLoader worker 里加载另一套大模型。

- **B** 的 `pairs.jsonl` 每行含 split、pair_key、suite、task_id、semantic_group、human_key、robot_key、target_key、target_length、同场景负例键、来源校验。方法 `video(key)` 返回只含 RGB 的 [16,224,224,3]；`target(key,step,horizon)` 返回当前 top、wrist、8 维物理状态、[H,7] 专家动作和 [H] 有效步掩码。最后一步不能无限重复计损失。另实现 `support(suite,task_id,rank,source)` 供隔离评测器加载 RGB，评测支持索引不能传入训练迭代器。
- **C** 的 `labels.jsonl` 以 B 键和原始示范键连接，记录 task 级映射质量。方法 `labels(video_key,target_key,step,request)` 返回下表辅助标签。支持特定阶段执行的监督和错误请求的 ready/done 负例，禁止给不可执行样本错误的动作监督。未知对齐项标 −1，只有无歧义且映射通过的标签才能训练。无 C 映射的 D 轨迹也保留动作损失，不能随便按长度借其他示范的阶段。
- **D** 的 `retries.jsonl` 每行含 split、pair_key、suite、task_id、target_key、failure_key、scene_hash、source_policy、init、条件和配对依据。方法 `target(key,step,horizon)` 同 B；`previous(failure_key)` 返回 [N,7] 上次已发命令与 [N,8] 或 [N+1,8] 同步状态；`supervision(key)` 只返回训练用 angle_vector 和 angle_valid。A 按 suite/task_id 从 B 取相同目标的两种视频，各自独立于失败与专家目标。不能把历史记录本身作为支持示范。

使用全局唯一键，例如 `human/libero_object/04/demo_00` 和 `robot/<lerobot_index>`。B 先发布键表，C 可先按原始键建立对应字典，D 以 suite、task_id 与其合并。行中的字符串、任务编号与绝对时间仅供加载、监督及审核。策略输入按白名单明确构造，不允许把整行 dict 交给模型。数据划分不依赖顺序随机打散后的单帧 ID。

## 三、联合前向

参考 [联合读出](joint_core.py) 和 [动作流桥接](policy_bridge.py)。从原 video_icl 的 `vid_a_robot` 结构创建 model，先 `policy_bridge.attach(model)`，再 nnx.split。初次用 `merge_base` 严格移植完整旧树。原 merge_pretrained 会按随机初始化规则过滤部分上下文参数，续训时禁止直接调用。恢复联合快照时直接还原全部 joint 叶子。确认 image_queries=64、16 帧、continuous_state=True、真实特征宽度与配置匹配。

训练 `train_loss` 的 batch 第一半是人手支持，第二半是机器人视频支持，相同位置两条样本共享同一 target。每半至少两种目标，semantic_group 是训练专用整数分组，不能在 actor 前向作为特征。step_mask 仅用于流匹配损失。status 为二元 ready、done。K=4。

| 变量 | 型别与形状 | 来源 |
|---|---|---|
| rgb / present | uint8 [B,16,224,224,3] / bool [B] | 仅一条支持视频，训练正常样本为真 |
| obs | 旧 CFObservation | `CFTransform.current(top,wrist,state,"")`，空 prompt，不含原任务语句；原有连续状态归一化、补零 |
| history | 三元组 [B,24,7]、[B,25,8]、bool [B,24] | 上次执行的 24 个命令和 25 个动作前状态，不足按有效转移掩码补齐，保留物理单位 |
| request | int32 [B] | AUTO=−1，手动为 0–3。训练的手动请求只提供用户可给的控制值 |
| actions / step_mask | [B,H,action_dim] / bool [B,H] | 复用原 CFTransform.actions。到子任务边界或轨迹尾部截断有效步 |
| count0 / segments | int32 [B] / [B,16] | 阶段总数减一、每个视频均匀采样时刻对应的阶段，未知 −1 |
| active / verbs | int32 [B] / [B,4] | 当前查询真实阶段、各视频阶段动作词，未知 −1 |
| status | [B,2] | 当前请求的 ready、done 各为 0 或 1，未知 −1 |
| angle_vector / angle_valid | [B,2] / bool [B] | 训练标签 sinθ、cosθ，以弧度求值；不适用为零向量和 False |

模型保留原 64 个全局示范 token。利用压缩前逐帧 SigLIP 特征预测有序分段，当前双相机特征与状态查询各段。历史命令和实际状态差分经过学习门控。两条残差都写入已有当前 token，训练和采样用同一规则。训练可微分配，部署使用预测段数。禁止将 64 个压缩查询直接解释为时间步。只缓存支持视频与固定 KV，每次规划重新计算局部选择和历史。空视频必须同时屏蔽全局 token 与局部读出，不能只给黑帧。

接入点为原 `contextflow/train.py` 中的 loader、init_train_state、loss_fn、梯度过滤与保存，推理侧替换原 policy.set_task 按任务选示范的逻辑。用 NNX 模型方法封装 `prepare` 与 `sample`，解码 7 维输出时复用原分位反归一化。sample 返回的原始 logits 和规范化动作不能未经检查直接发给环境。测一次 disable_read、disable_history 同时打开时的旧路径等价性。所有偏移和训练权重见代码，任何改动必须先版本化并在正式评测前冻结。

## 四、验收输出

B/C/D 各自封存一个 report 目录。以下路径均以该目录为根。JSONL 为 UTF-8，每行一个 JSON 对象，不允许 NaN 和填充成功值。

- `meta.json` 包含 role、contract（plan.fingerprint()）、model（candidate-final1 的树 SHA256）、cold_load、no_leakage 两个布尔值及对应审核文件路径。所有哈希为 64 位小写 hex。仅真正在独立进程冷加载并通过输入检查才可填 true。
- `primary.jsonl` 每行保留 `plan.py ROLE --jsonl` 提供的字段，再加下述结果。每个键唯一，正式数据按指定全量覆盖。缺样不得伪造；交付 partial 并列实际分母和原因。每张卡 slot 独立日志与可恢复分片，后续将各分片按键合并。
- 公共 `support_sha` 为预处理后的正确支持张量 SHA256。用连续 C 顺序数组的原始字节，uint8 [16,224,224,3]。同 task/source/rank 一致。scene_sha 为统一初态摘要；first_sha 为正确示范下第一次完整执行摘要。A 冻结同一函数供所有人使用。建议对「场景、实际条件、所有规划的规范输入摘要、每个实际发出的七维 float32 动作、步数与成功」按固定 JSON 字段顺序求 SHA256。排除机器名、计时、日志路径和角色。相同键不同结果要可查，不能删字段掩盖差异。
- B 增加 first_sha、wrong_sha、correct、wrong、blank。后三个是任务是否最终成功的布尔值。错配使用同来源、同 rank 的配对任务。无示范组不应见到全局或局部示范内容。
- C 增加 prefix_sha、requested、name、wrong_ordinal。ordinal 是 1 或 2，三个布尔量按原始所请求阶段的真实达成判定。另交 `auto.jsonl`，对 B 的正确视频查询逐项回放，保留同一键和 first_sha、support_sha，n 为有有效评分标签的查询数，correct、clock 为模型和时间基线预测正确的次数。补充未标注查询总数、边界与时段结果，不能只看逐帧平均准确率。
- D 增加 first_sha、first_success 以及 arms。首试成功时 arms 为空对象，失败时只含 history、reset、mismatch 三个布尔量。θ 进入评分表，不进 actor。无旋转时，D 与 B 的留出任务交集和 C 自动轨迹应匹配。

```bash
python3 score.py /path/to/B/report /path/to/C/report /path/to/D/report "$CANDIDATE_SHA256" > combined.json
```

这里的三个参数目录也可直接为各机已封存的评测快照根。合并器查清单、SHA 声明、共同输入、主比较和配对，不能替代冷启动、梯度、泄漏与录像审阅。
