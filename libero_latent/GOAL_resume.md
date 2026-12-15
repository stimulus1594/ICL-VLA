# 任务书（接手）：libero_latent 的剩余部分——E0.4 正式运行、核对和报告，在 qkjhj 上做

给 t-20261126001512-qkjhj 上新开的 goal 会话使用，写于 2026-12-03。

原任务书是 `libero_latent/GOAL.md`。原来的会话也在 qkjhj 上，12-03 被停掉了，机器还在。本任务从它停下的地方接着做。本文件没写到的，一律照原任务书做。

路径记法：`$ZW=/high_perf_store3/users/fuhu/zero-wam`，`$LL=$ZW/libero_latent`。

## 0. 现在的状态（2026-12-03 我核对过）

- **M0、M1 通过**，代码 tag 是 `latent_m1`。
- **`$LL/outputs/eval` 下已有 156 个结果文件**：
  - E5.0 的 58 个格子；
  - E0.4 的 4 个留出任务：K = 4，初始状态 0–49；
  - E0.4 的筛选：90 个 LIBERO-90 任务，初始状态 0–9，K = 1。其中 30 个是原定的（任务号 0、3、…、87），另外 60 个是上一会话等回复时加跑的，协议相同；
  - smoke 4 个。
- **版本**：除 smoke（版本 9e80bc2）以外，全部是 `latent_m1`，没有 dirty 版本。
  - 12-02 10:12 前后有 34 个结果的版本记成了 `latent_m1-dirty`。它们已经移到 `$LL/outputs/eval_dirty/`，对应的格子用干净的 `latent_m1` 重跑过，见 PROGRESS.md 的"10:12 版本记录出错"一节。
- **驱动可能还活着**：
  - 驱动 `lib/driver.py` 每 15 秒重读一次队列 `$LL/logs/queue.txt`。只有当队列里出现一行 `#end`、而且它上面的格子都做完了，驱动才退出。
  - 现在的队列里没有 `#end`。第 93 行是一句注释："e04_l90 cells go here after the screening …, then #end"。
  - 所以 12-02 09:52 在 qkjhj 上启动的驱动（`logs/driver.lock`：pid 2542737）很可能还在运行，只是没活可干。它的日志最后一行是 12-02 11:15。
- **未提交的文件**：上一会话写的报告代码 `lib/latent_checks.py`、`lib/latent_md.py`、`lib/latent_numbers.py`，以及 `scripts/move_dirty.sh`，都还没提交。
- **卡在 E0.4 选任务这一步**：原定 30 个任务里只有 3 个（6、12、33）的成功率在 20%–80% 之间。按原任务书第 7 节，这种情况要停下来问我。
  - `$LL/outputs/report/e04_selection.json` 里现在的 `selected` 是机械补足的结果（0、3、6、9、12、15、18、21、30、33），上一会话没有采用。

## 1. 决定（回复原任务书第 7 节的问题）

- **从全部 90 个任务里选。** 规则用 `e04_selection.json` 里记的那条：20%–80%（两端都含）；超过 10 个时取最接近 50% 的 10 个，平局取任务号小的。
  - 90 个任务里在区间内的有 15 个：6、11、12、14、19、22、29、33、38、43、44、49、53、59、77。
  - 按规则选中：**6、11、12、14、29、38、43、49、59、77**。
- **改选择文件**：
  - 把现在的 `$LL/outputs/report/e04_selection.json` 改名为 `e04_selection_screen30.json`，保留不动。
  - 新写一份 `e04_selection.json`：
    - `rule` 后面加一句"从 90 个任务里选：原定的 30 个只有 3 个在区间内，用户 12-03 决定"；
    - `tasks` 列出 90 个任务；
    - `selected` 是上面 10 个。
  - `lib/cells.py` 的 `e04_l90` 组就是从这个文件读任务的。
- 报告里写明这个决定，并列出原定 30 个任务和全部 90 个任务各自的筛选结果。

## 2. 规则

- 照原任务书第 2 节：只读目录、不改模型代码、`setsid nohup`、`PYTHONDONTWRITEBYTECODE=1`、git 命令用绝对路径。
- **所有新格子跑完之前，不改任何已跟踪的文件**，否则结果的版本会记成 dirty。新代码放在未跟踪的新文件里，跑完再一起提交。
- 执行记录接着写 `$LL/PROGRESS.md`，新的小节写明"接手"和主机名。

## 3. 机器和驱动

- **机器**：记下 `hostname`。确认 8 张卡上没有别的计算进程。可以有旧驱动在，它闲着时不占卡。
- **旧驱动**：
  - 用 `ps -p 2542737 -o pid,etime,cmd` 看它还在不在。
  - **还在**：不要另起驱动。按第 1 节写好新的 `e04_selection.json`，然后在 `logs/queue.txt` 末尾追加 `python -m cells list e04_l90` 列出的 10 个格子，最后再加一行 `#end`。旧驱动 15 秒内就会开始跑，跑完自己退出。
  - **不在了**：删掉旧锁 `logs/driver.lock`，按原任务书的方式启动新驱动：`setsid nohup python -m driver --queue logs/queue.txt --per_gpu 3 >> logs/driver.log 2>&1 < /dev/null &`。队列照上面一样追加格子和 `#end`。
  - 两种情况都把判断依据写进 PROGRESS.md：进程信息，以及日志里新格子的启动记录。
- 驱动只用 `logs/m0/egl_good_gpus.txt` 里的卡，也就是 qkjhj 上 M0 渲染自检通过的卡。开始前用 `scripts/m0_egl.sh` 再做一次渲染自检，结果要和原来的一样。
- 每格的参数由 `lib/cells.py` 按格子名决定：初始状态 0–29，K = 4，`--save_states 1`。10 格共 1,200 次。

## 4. 核对（原任务书 M2、M3 的验收）

- E0.4：正式运行的 1,200 次，加上留出任务的 800 次。
- 筛选：90 个任务共 900 次。
- E5.0：58 个格子。上一会话没有写下 M2 的验收，这次补上。
- 每项都要核对次数、初始状态、种子、条件、颜色修正和版本。上一会话写的 `lib/latent_checks.py` 可以接着用。

## 5. 报告（M4）

按原任务书第 5.2 节和第 6 节 M4 的要求，写 `$LL/outputs/report/REPORT.md`。

E0.4 的选任务要单独写一段：原定 30 个任务的筛选结果、90 个任务的筛选结果、选中的 10 个和选法。

## 6. 什么时候停下来问我

- 原任务书第 7 节的情况。"E0.4 选任务"那一条已经在第 1 节决定了，不算。
- 第 0 节的状态核对对不上，比如结果文件数、版本不对，或者有格子缺了。
- 旧驱动还在，但追加格子以后 2 分钟内没有开始跑；或者旧驱动在跑别的东西。

其他决定自己做，写进 PROGRESS.md。

## 附：goal 文本

在 qkjhj 上新开一个 kiro-cli 会话，贴下面这段：

```
/goal 按 /high_perf_store3/users/fuhu/zero-wam/libero_latent/GOAL_resume.md 接手 libero_latent 的剩余部分（原任务书 libero_latent/GOAL.md，原来的会话已停，机器还是 qkjhj）：先核对第 0 节的状态（156 个结果文件、版本），按第 1 节的决定从 90 个 LIBERO-90 任务里选 E0.4 的 10 个任务（6、11、12、14、29、38、43、49、59、77）并重写 outputs/report/e04_selection.json（旧文件改名保留）；按第 3 节先查旧驱动（pid 2542737）还在不在：还在就只往 logs/queue.txt 末尾追加 e04_l90 的 10 个格子和一行 #end，不在就删旧锁、起新驱动；跑完以后核对 E0.4 的 2,000 次、筛选的 900 次和 E5.0 的 58 格，然后按原任务书写 libero_latent/outputs/report/REPORT.md。完成标准：原任务书 M2、M3、M4 的验收全部通过，报告写明 E0.4 选任务的决定。执行记录接着写 libero_latent/PROGRESS.md。所有新格子跑完之前不改任何已跟踪的文件。遇到第 6 节的情况就停下来问我，其他决定自己做并记录。后台任务一律用 setsid nohup 启动。
```
