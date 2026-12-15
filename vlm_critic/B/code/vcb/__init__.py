"""vcb: training, inference and scoring of the VLM critics of vlm_critic B (vlm_critic/GOAL.md section 5).

Data, queries, prompts and metrics come only from A's vc package (cloned to vlm_critic/B/vc_code, used unchanged).

Modules
  paths    roots of vlm_critic/B (outputs, models, training data) and of A's files read here
  guard    audit hook: training and validation code cannot open test query files or A's test results
  chat     vc prompt parts -> chat messages and unified frames (PIL) for the Qwen3-VL processor / vLLM
  trainq   training queries from train-role episodes (GOAL.md 5.3): the vc query rules with random time points and a
           random training reference demo for sub, stratified by source, query type and label
"""
