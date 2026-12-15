# 失败历史切换与模态消融

**[打开 GOAL.md，复制服务器执行指令](GOAL.md)**

本轮实测已完成：90 个初态、13 组条件，共 1001 次重试，另有 4 项跨卡复核。

- [中文结论与分析](runs/switch_v1/CONCLUSION.md)
- [评测汇总](runs/switch_v1/test/report.md)与[完成情况核验](runs/switch_v1/AUDIT.md)
- [结果图表](runs/switch_v1/figures/)
- [完整结果包](runs/switch_v1/switch_test_results.zip)与 [SHA256 校验值](runs/switch_v1/switch_test_results.zip.sha256)

冻结 E51-H，在第二次尝试的第 6 次规划前切换历史。对照组共享同一首败和相同起步动作。默认 13 个条件，包含空历史、4 组固定或切换的历史、6 组模态屏蔽和 2 组交叉采样。所有新结果与[前轮时间消融](https://github.com/stimulus1594/ICL-VLA/tree/324d0c7fdba34c38a66a8ab8a1b0b927d0c9297a/failure_history_temporal)隔离存放。

## 在 8×H20 节点准备

在一个可写的新目录获取本任务和运行依赖。已有同级 `failure_history_45/` 时，也可以单独放置本目录。使用离线包时保留两个目录的相对位置。

```bash
export GIT_LFS_SKIP_SMUDGE=1
git clone --filter=blob:none --depth=1 --no-checkout https://github.com/stimulus1594/ICL-VLA.git icl-switch-job
cd icl-switch-job
git sparse-checkout set --no-cone '/failure_history_switch/' '/failure_history_45/'
git checkout main
cd failure_history_switch
bash run.sh plan
bash run.sh h20
```

只运行一个主进程。默认从原服务器读取 `/high_perf_store3/users/fuhu/zero-wam` 工作区和 `/high_perf_store3/evad-autolabeling/fuhu/shared` 共享卷。GitHub 与离线包均不含权重、原仿真环境或场景资源。不同节点的路径可用 `FH_ZW`、`FH_SHARED`、`FH_ENV`、`FH_TOKENIZER` 及 `FH_PREV` 覆盖。原服务器自定义环境已经生效时可设 `FH_ACTIVE_ENV=1`，须提供正确的 LL_ROOT、模型配置、元数据、缓存、EGL 和 PYTHONPATH。

| 命令 | 行为 |
|---|---|
| `bash run.sh plan` | 仅打印主实验及可选复查的分配 |
| `bash run.sh check8` | 对新目录执行 CPU、缓存、输入路径及 8 路渲染预检 |
| `bash run.sh h20` | 自动预检，运行主实验和跨卡复核，生成统计 |
| `bash run.sh status` | 查询当前输出目录进度 |
| `bash run.sh score` | 重新校验完整任务并计算配对统计，不启动模型推理 |
| `bash run.sh pack` | 重算后在本机打包，拒绝覆盖已有同名结果包 |

默认报表在 `runs/switch_v1/test/report.md`。需要其他输出位置时，先设置 `FHS_OUT` 并在监控、续跑、计分和打包时保持一致。若要完成图文分析和工程核查，请让服务器 Codex 按 GOAL.md 执行 M0–M5。脚本不会自行发布。可选反号复查单独使用 `FHS_OUT="$PWD/runs/mirror_v1" bash run.sh mirror`。

## 代码入口与验证

- [protocol.py](protocol.py) 固定条件、采样网格、任务和分支顺序。[worker.py](worker.py) 在调用旧推理接口之前选择缓存，执行过程中不重置策略或环境。
- [analyze.py](analyze.py) 验证切换前的观测、七维命令和状态，输出同起步配对差、精确检验、区间和轨迹诊断。[reference.json](reference.json) 仅用于检查前轮锚点。
- 在原 E5.1 环境下可运行 `python test_switch.py -v`。测试使用原运行器与模拟环境。另有 `python check_masks.py`，使用 JAX、项目的历史编码和注意力掩码实现以及小型替代模块，检查被屏蔽输入对有效输出的影响。真实模型和 GPU 仍需服务器验证。
- 如需复算存档摘要，用 `python protocol.py /path/to/failure_history_temporal/runs/temporal_v1 /tmp/switch_reference.json`，再用 `cmp reference.json /tmp/switch_reference.json` 核对。
