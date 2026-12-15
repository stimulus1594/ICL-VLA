# 新版科研图风格选择

沿用中文和四部分范围：研究背景和问题、动机、方法、实验结果。下方为新技能自带的风格预览，图内研究内容会替换为当前项目。

| 风格 | 风格 |
|---|---|
| **1．现代柔彩空气风（推荐）** | **2．现代前沿技术框线风** |
| ![风格1](style_previews/1_pastel_airy_ui_agentic_bo.jpg) | ![风格2](style_previews/2_modern_technical_vector_deepseek_mla.jpg) |
| 白底柔彩、轻阴影与清晰层次；适合研究总览。 | 精确张量、细线与严格拓扑；适合架构图。 |
| **3．编辑手绘模块风** | **4．有色语义分区图示风** |
| ![风格3](style_previews/3_illustrated_modular_agentic_matribo.jpg) | ![风格4](style_previews/4_paired_semantic_zones_dash.jpg) |
| 插画与模块组合，突出研究故事。 | 按语义职责分区，适合方法机制。 |
| **5．对比消融实验风** | **6．双保真度引导闭环风** |
| ![风格5](style_previews/5_contrast_ablation_kan.jpg) | ![风格6](style_previews/6_dual_fidelity_loop_labo.jpg) |
| 并列比较，突出输入与方法差异。 | 分层容器与反馈闭环，适合迭代叙事。 |

回复1—6，或回复“你来挑”允许代选。当前选择状态为pending。

当前会话未暴露原生生图接口，常见Gemini/OpenAI凭据环境变量也未设置。本地SVG/PDF/PNG绘图链可用；如果希望走这条路线，可一并回复“用SVG绘制”。不需要在对话中发送密钥。

风格选择要求来自 [fig-draw/SKILL.md](/root/.codex/skills/fig-draw/SKILL.md) 的首次出图门禁：“未点名风格且无参考图”时，“向用户展示 `references/previews/` 下全部 6 张预览图与一行特征后**立即停止**，不调用生图工具”。
