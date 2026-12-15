# ICL–π0.5 论文答辩风格研究汇报

已按确认的大纲完成 **20页原生可编辑PPT（18页主体＋2页备份）**，采用中文、白底深蓝与克制红色强调的科研答辩风格。

- [打开PowerPoint](ICL_PI05_Defense_Editable.pptx)
- [查看PDF](ICL_PI05_Defense_Editable.pdf)
- [中文逐页讲稿](speech.md)：同样写入了PPT的每页备注。
- [逐页内容](slides.md)
- [数据、结构与页面核对](QA_CHECKS.json)

![20页总览](overview.png)

## 汇报内容

1. 研究背景、问题定位与三类示范组织方式。
2. π0.5示范前缀、已知阶段检索库及B/G/R/K对照。
3. 固定示范索引、双种子原布局、位移、交换及历史图像/动作干预结果。
4. 过程画面不足的研究假设，以及F1/REP3/VID3/VID8的受控实验计划。
5. 研究局限、下一步验证顺序及两页实现与来源备份。

实验图表保留原始评测的两个训练种子；交换结果拆开O1/O2解释。F1/REP3/VID3/VID8在当前共享目录未发现评测产物，在汇报中保持“待验证”状态。

## 编辑与复用

标题、正文、表格、主要方法示意图和7张数据图表均为原生PowerPoint对象。图表包含嵌入的Excel数据，可在PowerPoint内编辑。第3页布局示意引用已核对的源图，其余方法示意主要由原生形状与文本构成。

字体主题为微软雅黑。PDF提供固定版式参考；本机预览使用Noto Sans CJK作为兼容字体。

## Skill安装与制作方式

`ningzimu/codex-ppt-skill` 已安装到 `/root/.codex/skills/codex-ppt`，共享运行环境位于 `/root/.codex-ppt-skill/.venv`，安装信息见 [installation_manifest.json](installation_manifest.json)。

你已确认“改用原生可编辑PPT，后续直接完成”。本次采用新skill的“科研答辩风”视觉参考，使用PptxGenJS生成原生对象；整页AI图片流程未执行。制作记录见 [BUILD_PROVENANCE.json](BUILD_PROVENANCE.json)。

## 数据与检查

- [主要结果与逐任务计数](data/numbers.json)
- [主评测逐回合表](data/primary_trials.csv)
- [来源哈希清单](data/source_manifest.json)
- [ctx_index原始结果与素材清单](data/outline_assets_manifest.json)
- [PPT图表数据](chart_data.json)
- [Office结构校验日志](office_validation.log)
- [最终PDF逐页图片与哈希](preview_manifest.json)

已核对20页与20条备注，7张图表的缓存数值及分类标签，嵌入的7个数据工作簿，并逐页检查最终1600×900预览。修复了路线图换行、曲线标签重叠、图表单位和标题对齐。

重建入口为 [build_deck.js](build_deck.js)，PDF预览脚本为 [render_preview.py](render_preview.py)，检查脚本为 [verify_deck.py](verify_deck.py)。脚本使用当前共享项目中的源数据及已安装的PPTX工具。
