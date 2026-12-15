"""vc: data, queries, prompts and scoring of vlm_critic (vlm_critic/GOAL.md sections 3 and 4).

Modules
  paths    roots of the read-only sources and of vlm_critic/A
  frames   image unification (every source and every method goes through vc.frames.unify)
  split    roles train / val / test_seen / test_unseen (GOAL.md 3.1)
  sources  readers of the hdf5 demos, gxllll failures, minhao branches and the new rollouts
  labels   subtask names, subtask text, done / sub labels
  episodes the episode index (data/episodes.jsonl)
  queries  done / sub / gvl queries (data/queries/<set>_<role>_<type>.jsonl)
  prompts  the English prompts and the readout of the answers
  score    metrics (AUC_end, AUC_first, boundary F1, progress rho, fork ranking, wrong-object, false alarms, bootstrap)
"""
