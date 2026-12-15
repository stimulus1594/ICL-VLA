# Zero-WAM 详细分析

日期：2026-11-25（UTC）。

依据：
- 官方代码 `Zero-WAM@08e2c4a`
- 论文 arXiv:2608.26103v2（HTML 版）
- 两个官方 checkpoint
- 本工作区的训练和评测日志
- GitHub issue #1–#17

标"实测"的数字都来自本机命令输出。计算脚本和原始输出都在本目录（见附录）。

---

## 1. Zero-WAM 是什么

Zero-WAM 是一个因果的"视频-动作"世界模型（world action model，WAM）。每一步先生成下一段机器人视频（2 个 latent 帧，约 0.64 秒），再根据这段生成的视频解码出同一时段的 32 个动作：

```
p(x[i+1], a[i+1] | x[≤i], a[≤i], c) = p_vid(x[i+1] | x[≤i], a[≤i], c) · p_act(a[i+1] | x[≤i], a[≤i], x[i+1], c)
```

动作分支相当于逆动力学模型：看着"想象出来的下一段视频"输出动作。任务条件 c 可以是语言，也可以是一段人类示范视频（in-context learning，ICL）。

论文要解决的是 zero-shot 跨任务：评测的 7 个 RoboTwin 任务没有任何机器人数据参与训练，推理时只给一段人类做这个任务的视频，不更新参数。

| 来源 | Zero-WAM 用到的部分 |
| --- | --- |
| Wan2.2-TI2V-5B | 视频主干：30 层、3072 维、48 通道 VAE。已用 hf-mirror 上的 config 核对过 |
| LingBot-VA | 把双向视频模型改成因果视频-动作模型；MoT 动作专家 |
| Next Forcing | 训练掩码、KV cache 推理、多 chunk 预测（原模型留在 `wan_va/modules/model.py`） |
| Zero-WAM 新增 | 人类视频 ICL 前缀、IFP 辅助目标（代码里叫 MCP）、HumanGen 数据 |

---

## 2. 模型结构

### 2.1 组成和参数量（实测，逐个读 safetensors 统计）

| 组件 | 参数量 | 说明 |
| --- | ---: | --- |
| 视频专家（30 个 block） | 4.91B | Wan2.2-5B 主干，含文本 cross-attn 的 K/V |
| 动作专家（30 个 block） | 4.34B | 同样 3072 维。QKV、FFN、输出层独立；cross-attn 的 K/V 与视频共享（state dict 里是别名） |
| IFP 头（4 个 block + 融合 MLP + 投影） | 1.36B | 只在训练时用。推理时加载但不调用 |
| 嵌入和输出层 | 0.18B | patch MLP、动作嵌入、时间嵌入、输出投影 |
| **合计（去掉别名）** | **10.79B** | 与官方 README 的 10.8B 一致。推理实际用到 9.43B |
| 文本编码器 | 11.4 GB（bf16） | UMT5-XXL encoder，24 层，4096 维 |
| VAE | 705M | Wan2.2 VAE，z=48，空间压缩 16 倍，时间压缩 4 倍 |

- pretrain 和 posttrain 的 transformer `config.json` 完全相同，只有权重不同。
- 动作专家用 3072 维，LingBot-VA 用 768 维。issue #5 里作者说这是"最直接的选择"，没做过降维消融。

### 2.2 一个 chunk 有多少 token（RoboTwin 配置）

- **观测**：3 路相机各缩放到 224×288。VAE 后每路 14×18，沿宽度拼成 14×54，再按 1×2×2 分块，每个 latent 帧 189 个 token。
- **一个推理 chunk**：2 个 latent 帧，378 个视频 token。开 ICL-CFG 时复制成两份，共 756 个（服务端日志 `cache after infer: {1: 756}`）。
- **动作**：每个 latent 帧 16 个动作 token，一个 chunk 32 个。观测写回 cache 后是 756 + 32 = 788 个（日志 `{0: 788}`）。
- **时间对应**：原始数据 50 fps，每 4 帧取 1 帧（12.5 fps），VAE 再压 4 倍。1 个 latent 帧对应 4 个视频帧、16 个 50 Hz 动作。1 个 chunk 约 0.64 秒。
- **人类视频**：320×448、12 fps、61–73 帧，编码成 16–19 个 latent 帧 × 10×14 个 patch，共 2240–2660 个 token（日志 `{2: 2660}`）。
- **一个训练样本**：带噪和干净目标视频各一份，加 ICL，加两份动作。片段中位数 11 个 latent 帧时约 7K token，最长（42 帧）约 20K token。

### 2.3 注意力规则

训练时一个样本拼成一条序列：

```
[带噪目标视频 | 干净目标视频 | 人类视频 ICL | 带噪动作 | 干净动作]
```

第 k 个 chunk 的视频帧号是 2k，动作帧号是 2k+1。

下表是把 `ICLAttentionBackend.build_training_self_mask` 的真实 mask 函数在一个玩具序列上求值的结果：2 个 chunk，每帧 1 个视频 token，每个 chunk 2 个动作 token，2 个 ICL token。行是 query，列是 key，x 表示能看到。

```
query \ key   Vn0  Vn1  Vc0  Vc1  ICL  ICL  An0  An0  An1  An1  Ac0  Ac0  Ac1  Ac1
 Vn0 (f=0)     x    .    .    .    x    x    .    .    .    .    .    .    .    .
 Vn1 (f=2)     .    x    x    .    x    x    .    .    .    .    x    x    .    .
 Vc0 (f=0)     .    .    x    .    x    x    .    .    .    .    .    .    .    .
 Vc1 (f=2)     .    .    x    x    x    x    .    .    .    .    x    x    .    .
 ICL (f=0)     .    .    .    .    x    x    .    .    .    .    .    .    .    .
 An0 (f=1)     .    .    x    .    .    .    x    x    .    .    .    .    .    .
 An1 (f=3)     .    .    x    x    .    .    .    .    x    x    x    x    .    .
 Ac0 (f=1)     .    .    x    .    .    .    .    .    .    .    x    x    .    .
 Ac1 (f=3)     .    .    x    x    .    .    .    .    .    .    x    x    x    x
```

（V=视频，A=动作，n=带噪，c=干净。同一 chunk 的两个动作 token 行相同，表里各保留一行。）

1. 带噪视频 chunk k 能看到：帧号更小的干净视频和干净动作（teacher forcing 的历史）、本 chunk 的带噪视频、全部 ICL。
2. 带噪动作 chunk k 能看到：帧号不超过 2k 的干净视频（包括本 chunk 的真值视频，这一项就是逆动力学）、更早的干净动作、本 chunk 的带噪动作。它看不到 ICL。
3. ICL 只看 ICL，块内双向，不受历史窗口限制。
4. 机器人历史有窗口：训练时在 4–64 个帧号之间随机，推理时固定 64，即 32 个 chunk，约 20 秒。

人类视频只进入视频分支。动作分支只能通过"视频分支生成的未来视频"间接拿到任务信息。这和论文公式 (7)(8) 一致。

推理时用 KV cache 和 ICL-CFG。下表用 `build_self_mask` 求值，场景是已缓存 ICL 和第一个观测 chunk、正在生成第二个 chunk：

```
视频 query     ICL  ICL  Vobs0 Vobs0 Vobs1 Vobs1 Aobs0 Aobs0  qV0  qV0  qV1  qV1
  V seq0        x    x    x     x     .     .     x     x     x    x    .    .
  V seq1        .    .    .     .     x     x     .     .     .    .    x    x
动作 query     ICL  ICL  Vobs0 Vobs0 Vobs1 Vobs1 Aobs0 Aobs0  qA0  qA0
  A seq0        .    .    x     x     .     .     x     x     x    x
```

- 条件分支（seq0）能看到 ICL，非条件分支（seq1）看不到。两个分支都用空文本。所以 ICL-CFG 比较的是"有人类视频"和"没有人类视频"，系数 5。
- 动作只有 seq0 一份，所以动作解码只看条件分支生成的视频。
- 非条件分支没有动作历史，因为动作只缓存在 seq0。测试 `test_icl_cfg_does_not_duplicate_observed_action_branch` 说明这是有意的设计。

### 2.4 每种 token 看哪段文本

- 机器人视频和动作看目标任务文本（cross-attn 序列 0）。评测时 `TARGET_TEXT_CFG=-1`，目标文本换成仓库自带的 `empty_text_emb.pt`。RoboTwin 生成的指令会传给服务端，也会被 T5 编码，但编码结果不会被用到。
- 人类视频 ICL token 看人类视频自己的文本（序列 1）。评测用的 7 个 latent 文件都带 `text_emb`，非零行数等于短描述 `text` 的 token 数。例如 place_object_scale 是 19 行，对应 "Use one hand to pick up the blue bell object and place it on the digital scale."，而不是 264 个 token 的长描述。

所以评测时"不给文字指令"只对机器人一侧成立。人类视频一侧仍有一句任务描述，经过 ICL token 间接影响机器人视频。issue #7 里作者确认了这一点。

### 2.5 IFP（代码里叫 MCP）

- 从主干第 3、11、19、29 层收集目标视频的隐状态，拼接后用 MLP 融合成一份表示。
- 共 4 个头，每个头是 1 个完整的 transformer block。它们分别去噪当前 chunk 之后第 1、3、5、7 个 chunk 的视频（`future_chunk_offset = 1 + 2i`）。损失权重 0.5/0.25/0.15/0.1，flow 的 shift 用 10。
- IFP 头看不到人类视频，只能用主干的隐状态。要预测更远的未来，主干就得把人类视频里的任务信息编码进去。论文的说法是，这能压制"只看最近机器人历史就能预测下一个 chunk"的捷径。
- 超出片段结尾的未来帧不计损失（`valid_mask`）。

---

## 3. 训练

### 3.1 目标和超参

来源：`zerowam_train_config.py`、`va_robotwin_train_cfg.py`、`train.py`。

| 项 | 值 |
| --- | --- |
| 视频损失 | flow matching，预测速度 ε − x，shift 5，按时间步加权 |
| 动作损失 | flow matching，shift 1，不加权，按动作 mask 求平均 |
| IFP 损失 | 4 项加权和，shift 10 |
| 总损失 | 视频 + 动作 + IFP，三项系数都是 1 |
| 历史加噪 | 50% 的样本给干净历史加随机噪声（`noisy_img_prob`） |
| 条件 dropout | ICL 丢弃 10%；目标文本丢弃 40%（换成空文本） |
| chunk / 窗口 | 训练时随机 1–4 / 4–64；推理时固定 2 / 64 |
| 优化器 | AdamW，lr 1e-4，β=(0.9, 0.95)，wd 0.01；warmup 200 步后恒定，没有衰减；梯度裁剪 1.0；梯度范数超过 20 时跳过这一步 |
| batch | 每卡 1 个样本（代码强制），全局 batch 等于卡数 |
| 并行和精度 | FSDP2：fp32 主权重分片，前向 bf16，梯度规约 fp32。每个 block 做 activation checkpointing |
| checkpoint | 只存 transformer（bf16，22 GB），不存优化器状态，不能续训 |

两个 dropout 相互独立，所以训练样本的条件组合约为：

| 条件 | 占比 |
| --- | ---: |
| 文本 + 人类视频 | 54% |
| 只有人类视频 | 36% |
| 只有文本 | 6% |
| 都没有 | 4% |

评测用到的是"只有人类视频"（条件分支）和"都没有"（非条件分支）这两种。

### 3.2 预训练和后训练

| | 预训练（`zero-wam-pretrain`） | 官方后训练（`zero-wam-posttrain-robotwin`） | 本工作区的 sn8 / mn3 |
| --- | --- | --- | --- |
| 初始化 | Wan2.2-TI2V-5B，加动作专家（由视频分支初始化）和 IFP | zero-wam-pretrain | zero-wam-pretrain |
| 数据 | Task-diverse VA : HumanGen ICL = 1:5。VA 由 5 个公开数据集按任务重采样，6000 多个任务，每 epoch 约 40 万条；ICL 包括 External 41K 对和 In-house 30K 对 | VA : HumanGen : RoboTwin ICL = 2:10:3 | 只有 RoboTwin ICL：43 个任务，2149 个样本 |
| 规模 | 15,360 GPU 小时，每卡打包到 160K token | 64 卡 × 4,000 步，每卡打包到 160K token | 8 卡 × 46k 步 / 24 卡 × 43.9k 步，每卡 1 个样本 |
| 能否用开源数据复现 | 不能：VA 和 In-house ICL 没开源 | 不能：原因同上。官方 README 也写明，用开源数据后训练出来的模型会和发布的不同 | 正在跑 |

预训练让模型学会按人类视频或文字去做各种任务。后训练让它适应 RoboTwin 的双臂机器人、相机和动作空间，同时尽量保留跨任务能力。官方后训练里，RoboTwin 样本只占 3/15。

作者在 issue #4 给过一组对照数据：不做预训练、只用 RoboTwin（带 ICL）后训练，平均 36.36%；完整的 Zero-WAM 是 46.95%。

---

## 4. 数据

### 4.1 RoboTwin ICL 子集（实测）

- manifest 共 2499 对，50 个任务，每个任务 50 对（place_object_stand 是 49 对）。semantic 和 physics 打分全部是 5/5。
- 训练用 43 个任务，共 2149 个样本。7 个评测任务的机器人数据也在下载包里，loader 按名字排除它们，并要求正好剩 43 个任务，否则报错。sn8 的训练日志和 mn3 rank 0 的 `stdout.log` 里都有 `Excluded held-out task datasets: ...` 这一行。
- 2149 个训练对只用了 854 个不同的人类视频。其中 1985 对（92%）的人类视频同时配给了别的机器人 episode，一个视频最多配 7 条。manifest 的 `selection_rule` 写明，补充的机器人视频会随机复用同一任务的人类视频。所以配对是同任务级别的，人类视频里的物体摆放一般和机器人轨迹不同。
- 人类视频由 Kling-v3 生成（`generated_video_kling-v3.mp4`）。本机只下载了 latent（`human_latents`），没有下载 mp4。评测日志里没有出现 `MP4_FALLBACK`，说明评测全部用的是预计算的 latent。
- 机器人片段都从第 0 帧开始，长度 5–42 个 latent 帧，中位数 11（每个任务抽 3 条统计）。

### 4.2 动作表示

- RoboTwin 动作是 16 维末端位姿：每只手 xyz、四元数和夹爪。
- 训练时转成相对 episode 初始位姿的值（`relative_robotwin_action`），客户端执行前再把初始位姿加回去（`add_init_pose`）。
- 按 1% 和 99% 分位数归一化到 [−1, 1]，截断到 [−2, 2]。然后放进模型统一的 30 维动作空间：通道 0–6 和 28 是左手，7–13 和 29 是右手，其余通道被 mask 掉。
- 第一个 latent 帧对应初始的单帧图像，没有动作，补 16 个零。推理时第一个 chunk 也把这一帧的动作置零，客户端会跳过前 16 个动作。

### 4.3 "未见任务"和训练任务有多像

下表按任务名和描述列出每个评测任务最接近的训练任务：

| 未见任务 | 最接近的训练任务 |
| --- | --- |
| place_object_scale | place_object_stand、place_object_basket、place_mouse_pad |
| stamp_seal | press_stapler、place_mouse_pad、move_pillbottle_pad |
| open_microwave | open_laptop、put_object_cabinet（开抽屉） |
| move_stapler_pad | move_pillbottle_pad、press_stapler（同一个物体） |
| place_bread_basket | place_bread_skillet、place_can_basket、place_object_basket |
| place_empty_cup | place_container_plate、place_phone_stand |
| stack_blocks_three | stack_blocks_two、stack_bowls_three |

这些任务"没有机器人数据参与训练"，但动作模式在训练集里大多有近似的任务。issue #7 里也有用户提出同样的看法。

### 4.4 没有的数据

- Task-diverse VA 和 Pre-train ICL (In-house) 没有开源。
- Pre-train ICL (External) 只开源了一部分。issue #15 指出论文写的是 41,188 对，实际发布 35,228 对。本机没有下载这部分。

---

## 5. 推理和评测

### 5.1 一个 episode 的流程

1. **reset**：编码指令（编码结果不会被用到）；读入人类视频 latent，前向一次写进 KV cache。这部分 cache 的类型是 2，整个 episode 都保留。
2. **每个 chunk**：
   - 视频：从噪声开始去噪 50 步，每步前向一次，条件和非条件两份拼在同一条序列里。第 51 次前向用 t=0，把生成的视频写进 cache。
   - 动作：去噪 50 步，每步前向一次。动作 token 看 cache 里的视频（包括刚生成的这一段）和历史动作。
   - 客户端执行 32 个末端位姿动作，每 4 个动作取一帧观测，共 8 帧。
   - 服务端删掉生成的视频，换成真实观测编码出的 latent，连同刚才预测的动作一起写进 cache。超出窗口的旧观测被删掉。
3. 达到成功条件或步数上限时结束。

每个 chunk 共 51 次视频前向和 50 次动作前向。

### 5.2 评测协议

- 7 个任务，每个任务固定 1 段人类视频（`robotwin_icl_human_videos.py`）。这些视频是由评测任务自己的机器人示范生成的；这些示范没有参与训练。
- seed 从 100000×(1+SEED) 开始。每个 seed 先让 RoboTwin 的专家规划器跑一遍，专家失败就跳过这个 seed。
- 步数上限：open_microwave 1500，stack_blocks_three 1200，place_bread_basket 700，place_empty_cup 500，其余任务 400。
- move_stapler_pad 和 stamp_seal 用的是 Zero-WAM 改过的成功条件：前者不再要求 yaw，后者容差从 1 cm 放宽到 3 cm。已核对 `RoboTwin/envs/` 下这两个文件与 Zero-WAM 提供的版本完全一致，原文件备份为 `*.upstream`。
- 论文的协议是 3 个评测 seed，每个 seed 每个任务跑 100 次。

### 5.3 耗时和显存（实测）

| 项 | 数值 | 来源 |
| --- | --- | --- |
| 模型推理，每个 chunk | 中位数 16.6 s（p10 14.0 s，p90 21.1 s） | run2 的 8 个服务端日志，共 2677 个 chunk |
| 执行动作、渲染、写回观测，每个 chunk | 中位数 8.8 s | 同上 |
| 模型推理占墙钟时间 | 65% | 同上 |
| 每个 episode | open_microwave 20.0 min，stack_blocks_three 16.9，place_bread_basket 7.1，place_empty_cup 5.5，place_object_scale 4.7，stamp_seal 3.8，move_stapler_pad 2.7 | run1 的 status 文件 |
| 吞吐 | 约 9.2 GPU·分钟 / episode，run1 和 run2 相同 | 700 ep / (8 卡 × 13.47 h)；140 ep / (8 卡 × 2.71 h) |
| 服务端显存 | 加载后约 34.5 GB（transformer 21.6 + T5 11.4 + VAE 1.4）；一个 move_stapler_pad episode 中峰值 39.8 GB | 今天在 GPU 7 上跑 `smoke_eval.sh`，每 4 秒采一次 nvidia-smi |
| 仿真客户端显存 | 峰值 5.9 GB | 同上 |

长任务的显存（估算，未实测）：

- 每个 chunk 写进 cache 的观测，加上补齐到 128 的 padding，共 896 个 token，KV 约 330 MB。
- 窗口最多保留 32 个 chunk，约 10.6 GB；ICL 再加约 1 GB。
- 所以长任务单个服务端大约 50 GB，与 `eval_ckpt_compare.sh` 预检时假设的 55 GB 接近。

推理时没用上的显存：

- T5 编码器 11.4 GB 常驻 GPU，但在 `TARGET_TEXT_CFG=-1` 下它的输出不会被用到。
- IFP 权重约 2.7 GB 被加载了，推理时不调用。

---

## 6. 本工作区的实验

### 6.1 两次后训练

| | sn8 | mn3 |
| --- | --- | --- |
| 机器 | t-20261118181804-f7nx7，8×H20，无 RDMA | 3 个节点 × 8 卡 = 24 卡，有 RDMA（4 张 mlx5） |
| 开始时间 | 2026-11-19 09:33 | 2026-11-19 19:56 |
| 状态 | 11-23 18:58 在第 46,073 步收到 SIGTERM。`icl/README.md` 第 0 节记录了这次停止，最后一个完整 checkpoint 是 46000 | 截至 11-25 04:59 在 43,868 / 50,000 步，按当前速度还要约 18 小时 |
| 速度 | 8.2 s/步 | 10.6 s/步 |
| 已见样本 | 36.9 万，约 171 个 epoch | 105 万，约 490 个 epoch |
| checkpoint | 1k–46k，每 1k 步一个 | 1k–43k |

两次运行共 89 个 checkpoint，每个 22 GB，合计约 1.96 TB。

loss 曲线（解析 tqdm 日志，按区间取平均）：

| 步数区间 | sn8 视频 | sn8 动作 | sn8 IFP | mn3 视频 | mn3 动作 | mn3 IFP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–4k | 0.219 | 0.0102 | 0.289 | 0.191 | 0.0063 | 0.264 |
| 8–12k | 0.174 | 0.0053 | 0.245 | 0.116 | 0.0033 | 0.207 |
| 16–20k | 0.144 | 0.0042 | 0.224 | 0.079 | 0.0027 | 0.172 |
| 28–32k | 0.109 | 0.0034 | 0.200 | 0.056 | 0.0023 | 0.138 |
| 40–44k | 0.087 | 0.0029 | 0.179 | 0.045 | 0.0021 | 0.117 |

两次运行都没有被跳过的优化步。loss 一直在降。训练集只有 2149 个片段，每个片段已经被看过 171–490 遍。

### 6.2 评测结果

设置：每个任务 20 次，ICL_CFG=5，TARGET_TEXT_CFG=-1，seed 从 100000 开始。mn3_35k 来自 run2，其余来自 run1。

| 任务 | 论文 | 官方 | sn8_30k | sn8_40k | mn3_17k | mn3_28k | mn3_35k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open_microwave | 59.00 | 14/20 | 0/20 | 2/20 | 0/20 | 1/20 | 2/20 |
| stack_blocks_three | 9.00 | 4/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| place_bread_basket | 35.00 | 9/20 | 11/20 | 9/20 | 8/20 | 8/20 | 6/20 |
| place_empty_cup | 84.87 | 16/20 | 8/20 | 4/20 | 5/20 | 8/20 | 8/20 |
| place_object_scale | 24.67 | 4/20 | 4/20 | 5/20 | 2/20 | 6/20 | 2/20 |
| stamp_seal | 47.00 | 8/20 | 8/20 | 6/20 | 16/20 | 8/20 | 8/20 |
| move_stapler_pad | 69.14 | 19/20 | 16/20 | 17/20 | 16/20 | 18/20 | 17/20 |
| **平均** | **46.95** | **52.9%** | **33.6%** | **30.7%** | **33.6%** | **35.0%** | **30.7%** |

官方模型 74/140 = 52.9%，95% Wilson 区间 44.6–60.9%，论文的 46.95% 在区间内。单任务里只有 move_stapler_pad（19/20，区间 76.4–99.1%）高于论文的 69.14%。所以本机复现的官方结果与论文一致。

### 6.3 配对比较

只统计两边都跑过的 seed，检验用 McNemar 精确检验：

| 模型 | 共享 seed | 官方 | 该模型 | 差 | p | 去掉 open_microwave 后的差 | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sn8_30k | 133 | 53.4% | 34.6% | −18.8 pp | 0.001 | −10.4 pp | 0.088 |
| sn8_40k | 136 | 52.9% | 30.9% | −22.1 pp | 7e-5 | −16.9 pp | 0.0045 |
| mn3_17k | 134 | 54.5% | 34.3% | −20.1 pp | 4e-4 | −12.0 pp | 0.044 |
| mn3_28k | 133 | 53.4% | 35.3% | −18.0 pp | 0.0015 | −10.3 pp | 0.088 |
| mn3_35k | 134 | 53.0% | 30.6% | −22.4 pp | 7e-5 | −15.5 pp | 0.0079 |

- 本工作区的 5 个 checkpoint 两两之间差别都在 ±4.6 pp 以内，p ≥ 0.34。17k、28k、35k 之间看不出进步，sn8 和 mn3 之间也看不出差别。
- 差距主要来自两个任务。open_microwave 上，官方成功而我们失败的 seed 有 10–13 个，反过来只有 0–1 个。place_empty_cup 上是 10–12 个对 0–3 个。
- stack_blocks_three 官方 4/20，我们的 checkpoint 全部是 0。
- 其余任务没有显著差别。stamp_seal 上 mn3_17k（16/20）反而比官方（8/20）好，p=0.016。
- 我们的结果和作者给的"无预训练、只用 RoboTwin 后训练"的 36.36%（issue #4）在同一范围。两者的评测次数不同，只能这样粗略比较。

### 6.4 权重偏移（实测）

对全部 30 个 block（视频专家和动作专家）的权重，计算：

- 相对偏移：‖W − W_pretrain‖ / ‖W_pretrain‖
- 与官方更新方向（W_official − W_pretrain）的余弦

| 步数 | sn8 偏移 | sn8 余弦 | mn3 偏移 | mn3 余弦 |
| ---: | ---: | ---: | ---: | ---: |
| 1k | 0.077 | 0.088 | 0.072 | 0.116 |
| 2k | 0.113 | 0.105 | 0.108 | 0.130 |
| 5k | 0.184 | 0.118 | 0.181 | 0.130 |
| 10k | 0.263 | 0.117 | 0.268 | 0.117 |
| 17k | | | 0.357 | 0.106 |
| 20k | 0.377 | 0.107 | | |
| **官方后训练** | **0.143** | | | |

按组件分（sn8_40k / mn3_35k / 官方）：

| 组件 | 偏移 | 与官方方向的余弦 | sn8 与 mn3 方向的余弦 |
| --- | --- | --- | ---: |
| 视频专家 | 0.628 / 0.592 / 0.153 | 0.089 / 0.088 | 0.281 |
| 动作专家 | 0.407 / 0.410 / 0.131 | 0.104 / 0.100 | 0.377 |
| IFP 头 | 0.620 / 0.608 / 0.135 | 0.226 / 0.215 | 0.575 |

- 官方后训练把主干权重改动了 14.3%。我们的两次运行在 2k–5k 步之间就超过了这个幅度；到 35k–40k 步时，视频专家改动了 59–63%，是官方的 4 倍左右。
- 我们的更新方向和官方的余弦始终只有 0.09–0.13。作为参照，sn8 和 mn3 用的是同样的数据，两者视频专家更新方向的余弦也只有 0.28。

### 6.5 解读

现有证据指向同一个结论。只用 RoboTwin 的 2149 个样本长时间后训练，模型会越来越贴合这 43 个训练任务，离预训练权重越来越远，跨任务能力退回到"没有预训练"那一档。官方后训练里 RoboTwin 只占 3/15 的样本，权重只改动了 14%。

这是从现有数据推出来的。下面两个实验可以直接验证：

1. 评测 2k–5k 步的 checkpoint。它们的权重偏移和官方相当，文件已经在磁盘上。
2. 在 7 个评测任务的机器人数据上算验证 loss（数据在下载包里，只是被训练排除了），看它从哪一步开始上升。

另一个参照来自 DPT 探针：官方模型在 8 个训练任务上（每个任务 10 个场景 × 4 次），一次成功率平均只有 33.8%，低于它在 7 个未见任务上的 52.9%。两边任务难度和人类视频的选取方式都不同，不能直接比较，但至少说明它在训练任务上并没有明显更好。issue #8 也有用户报告训练任务和未见任务的成功率差不多。

---

## 7. 评测流程里发现的问题

1. **各模型跑的 seed 不完全相同。** 客户端从起始 seed 往后数，跳过专家规划失败的 seed，直到凑够 N 个。专家规划在两次运行之间不可复现：同样是 open_microwave，官方那次跳过了 2 个 seed，sn8_30k 那次跳过了 4 个（日志里是 `target_pose cannot be None`）。结果每个模型与官方共享的 seed 只有 129–136 个（共 140 个）。工作区 README 里"所有模型用同一批场景""结果和之前的评测逐个 seed 对得上"这两句并不完全成立。
2. **分片模式会把 seed 跑两遍。** run2 把官方用过的 seed 每 2 个切成一片，每片只告诉客户端起始 seed 和数量。如果片里的第二个 seed 这次专家规划失败，客户端就会接着跑到下一片的 seed。run2 因此有 6 个 seed 跑了两次、6 个 seed 没跑；open_microwave 只覆盖了 18 个不同的 seed。
3. **策略采样没有设随机种子。** 服务端和模型代码里都没有 `manual_seed`，去噪噪声每次都不同，同一个 seed 重跑结果会变。run2 里跑了两次的 6 个 seed，有 3 个结果翻转。DPT 探针里，每个任务的 10 个场景中有 2–9 个是 4 次尝试有成有败。
4. **样本量偏小。** 每个任务 20 次时，单任务的 95% 区间约 ±22 pp；7 个任务共 140 次，平均值约 ±8 pp。用来筛 checkpoint 够用，用来报最终数字不够。
5. **open_microwave 有仿真物理问题。** issue #13 报告门会因为仿真问题自己打开，作者确认了，并建议暂时排除这个任务。在我们和官方的差距里，它约占 9 pp。

建议的修法（未实施）：

- 给客户端传明确的 seed 列表，已经验证过的 seed 不再重跑专家检查。
- 需要逐 seed 可比时，每个 episode 用它的 seed 设置 torch 随机种子。这会让协议和官方不一致，需要你决定。

---

## 8. GitHub issue 里的相关讨论

截至 2026-11-25 共 17 个 issue，相关的如下：

| # | 问题 | 回复和结论 |
| --- | --- | --- |
| 4 | 不做预训练、只做后训练会掉多少 | 作者：只用 RoboTwin（带 ICL）后训练，平均 36.36%，stack_blocks_three 为 0。后训练时不混 VA 和 HumanGen 的设置没测过 |
| 5 | 动作专家为什么用 3072 维；真机后训练的配比 | 3072 只是图省事，没做消融。真机后训练和 ICL 预训练数据按 1:1 混合，不同任务族分开训练 |
| 6 | 只用开源数据后训练效果如何 | 作者没测过。内部数据质量更高，预计用开源数据会差一些 |
| 7 | 推理时用不用文字 | 作者：机器人一侧用空文本，人类视频一侧仍用视频的文字描述。有用户去掉人类侧文字后没看到明显下降；有用户去掉视频、只给文字也有成功率；只给人类视频最后一帧也没掉多少 |
| 8 | 训练任务上的表现 | 有用户发现训练任务和未见任务成功率差不多。作者没测过训练任务 |
| 13 | open_microwave 的物理问题 | 作者确认，建议排除这个任务 |
| 15 | External ICL 数量对不上 | 论文 41,188 对，发布 35,228 对（已关闭） |
| 16 | 部分 RoboTwin 机器人视频解码出的帧数不对 | 未解决 |
| 17 | 去掉 ICL 的消融（11-24 新开） | 用户报告有 ICL 40.0%、无 ICL 34.3%，每个任务样本很少 |

#7、#8、#17 合起来指向同一个问题：在 RoboTwin 上，人类视频到底贡献了多少。现有证据的样本都太小，还不能下结论。

---

## 9. 论文和代码不一致的地方

| 项 | 论文 | 代码 |
| --- | --- | --- |
| ICL 的 RoPE 高度偏移 ΔH | 32 | 24（训练和推理配置都是） |
| IFP 损失权重 | 0.5/0.25/0.15/0.15 | 0.5/0.25/0.15/0.1（README 也是） |
| 每卡样本数 | 打包到 160K token | 每卡 1 个样本，代码强制 |
| 后训练 | 64 卡 × 4000 步，VA:HumanGen:RoboTwin = 2:10:3 | README 的配方只用 RoboTwin（可选加 External），默认 50,000 步 |
| External ICL 数量 | 41,188 对 | 发布 35,228 对 |

---

## 10. 建议

**如果目标是复现官方后训练：**

1. 先评测 sn8 和 mn3 的 2k–5k 步 checkpoint。用 run2 的分片方式，一个模型约 2.7 小时。
2. 下载 External ICL 数据混进来训练（`DATASETS="robotwin:...,agibot:...,..."`）。步数按论文的量级定（全局样本数接近 64 卡 × 4000 步），并加学习率衰减。
3. mn3 还在占用 24 张卡。现有证据显示 35k 之后的 checkpoint 不太可能更好。要不要停掉由你决定；停了之后不能续训。

**如果目标是让评测更可信：**

1. 修掉第 7 节的 seed 列表和重复问题。
2. 最终数字按论文协议跑：3 个 seed × 每任务 100 次。同时报 Wilson 区间，open_microwave 单独列出。
3. 想知道人类视频贡献多少：对官方模型在同一批 seed 上跑 `use_icl=False`，和有 ICL 的结果做配对比较。

**如果目标是更快：**

1. 模型推理占 65% 的时间。RoboTwin 配置是视频 50 步 + 动作 50 步，franka/demo 配置是 5 + 10 步。按前向次数粗估，减步数后整体可能快 2 倍左右，但可能影响成功率，需要先小规模对比。
2. 每张卡跑两对服务端/客户端。短任务的显存够用（每对约 40 + 6 GB），长任务偏紧。把 T5 移出 GPU 可以每个服务端省 11.4 GB，它的输出在当前设置下本来就不用。两个服务端会争用算力，收益来自利用那 35% 的仿真时间，估计最多快约 1.5 倍。

---

## 附录：数字来源

| 数字 | 方法 / 文件 |
| --- | --- |
| 参数量 | 遍历 posttrain 的 safetensors，按 key 分组统计，扣掉 `attn2.action_to_k/v` 和 `action_norm_k` 别名 |
| 训练和推理的 mask | 在 CPU 上对 `build_training_self_mask` / `build_self_mask` 的 mask 函数做稠密求值 |
| ICL 文本 | 统计 latent 文件里 `text_emb` 的非零行数，与 tokenizer 对 `text` 的分词数比较 |
| 数据统计 | `ICL_config_robotwin.json`；各任务的 `meta/episodes.jsonl` 和 latent 文件头 |
| loss 曲线 | `parse_train.py`，解析两个训练日志的 tqdm 行 |
| 每集结果和配对检验 | `episode_results_run1_run2.json`，解析 run1/run2 客户端日志里的 `Success!/Fail!` 和 `current seed` |
| 推理耗时 | run2 服务端日志里 `cache after observation` 到 `cache after infer` 的时间差 |
| 显存 | `gpu7_memory_smoke_move_stapler_pad.log`：GPU 7 上跑 `scripts/smoke_eval.sh move_stapler_pad 1`（1/1 成功），每 4 秒采一次 nvidia-smi |
| 权重偏移 | `delta.py` → `weight_delta.txt`；`drift.py` → `weight_drift.txt` |
| 测试 | `run_tests.log`：`scripts/run_tests.sh`，86 个通过（原有 68 个 + DPT 新增 18 个），渲染检查 Render Well |
| 论文细节 | arXiv HTML v2：§3.3 IFP，§4.1 超参和预训练，§4.2 后训练配比 2:10:3 |
| issue | GitHub API `repos/robbyant-research/Zero-WAM/issues` 及各 issue 的 comments |
