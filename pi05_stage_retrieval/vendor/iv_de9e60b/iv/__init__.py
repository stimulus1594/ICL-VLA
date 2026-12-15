"""ici_vla: reproduction of ICI-VLA (arXiv:2609.07581) on LIBERO and its test on held-out tasks (ici_vla/GOAL.md).

Modules imported by the evaluation client (conda_envs/openpi) must not import torch / transformers / vllm:
consts, text, splits, client, eval_main, gt_planner. The others run in the VLM environment ($IV/envs/vlm).
"""
