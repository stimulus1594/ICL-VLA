# E51-H 第六轮：历史引导的动作校准

本目录归档四个独立 8×H20 节点的最终结果。四个角色使用同一协议
`c33cfdc42caa49e62786b2007862345937ce45f3a35e2751accaf0b31bd34953` 和 E51-H
9999 检查点；压缩包通过 Git LFS 保存，旁边的 `.sha256` 文件是包外校验和。

## 主结果

| 角色 | 预设比较 | 差值（百分点） | 95% CI | 原始 p | Holm-8 p |
| --- | --- | ---: | --- | ---: | ---: |
| A | outer `plus − own` | +31.15 | [26.43, 35.94] | 1.90e-18 | 1.52e-17 |
| A | outer `plus − sign15` | −8.72 | [−12.65, −4.95] | 8.42e-05 | 5.05e-04 |
| B | held `plus − own` | +0.00 | [−6.60, 6.54] | 1 | 1 |
| B | transfer `plus − own` | +21.82 | [13.33, 30.36] | 1.24e-04 | 6.22e-04 |
| C | mixed `plus − own` | +33.33 | [28.05, 38.53] | 1.69e-17 | 1.18e-16 |
| C | pure `plus − own` | −10.39 | [−19.52, 0.00] | 9.63e-02 | 2.79e-01 |
| D | new `adaptive − plus` | −4.52 | [−8.87, 0.00] | 9.31e-02 | 2.79e-01 |
| D | new `adaptive − own` | +15.08 | [6.96, 23.27] | 1.93e-03 | 7.72e-03 |

合并统计由 `failure_history_calibration/statistics6.py` 重新计算，结果见
[`combined.json`](combined.json)。A/D 的 360 条重叠首试逐字段一致，`anchor37.mismatches`
为空。Holm-8 数值是本轮八项预设比较的统一校正，不代表跨模型或真机泛化。

## 结果包

每个角色目录同时提供 `CONCLUSION.md`、`metrics.json`、条件汇总表和小型图表；完整审计、复现代码、原始结果 JSON 和报告图随对应 ZIP 一起提供。

- [A：角度与方向对照](A/CONCLUSION.md) · [R6_A_results.zip](A/R6_A_results.zip)
- [B：目标任务迁移](B/CONCLUSION.md) · [R6_B_results.zip](B/R6_B_results.zip)
- [C：增益与动作延迟](C/CONCLUSION.md) · [R6_C_results.zip](C/R6_C_results.zip)
- [D：低开销校准](D/CONCLUSION.md) · [R6_D_results.zip](D/R6_D_results.zip)

## SHA-256

```text
fa20452dc13ab286f31527d1c6928db86fdeb93e00d38744c63afbb7a6b712ce  A/R6_A_results.zip
eac01cc2c5a3aac17337be16108075784c8babb7e7b8f3dd4ae6166130da627c  B/R6_B_results.zip
24c2e62589f7b50070a48a493d812f2335aef73b23befe6d673e960ecaa13f8e  C/R6_C_results.zip
3e96cb00c2095c0098a7125ead2eb11cd6ccc7e7f2bb5526296197e968bab510  D/R6_D_results.zip
```

克隆后运行 `git lfs install` 和 `git lfs pull` 获取四个压缩包。结果包不包含模型权重、训练数据、凭据或宿主机私有标识；报告中的 p 值和区间只适用于本轮冻结检查点、任务、初态和协议。
