# vlm_critic A code (`vc` package, recorder, scripts)

Task: `vlm_critic/GOAL.md` sections 3 and 4. B reads data only through `vc` (clone this repository, check out the tag
named in `DONE_STAGE1.json` / `DONE_DATA.json` / `DONE_A.json`, put its root on `PYTHONPATH`; `vc` needs numpy, pillow,
h5py, pyarrow and scipy).

```python
from vc import episodes as E, sources as S, queries as Q, prompts as PR, score as SC, labels as L

eps = E.load()                       # data/episodes.jsonl rows (dicts), E.by_id() for a dict
e = E.by_id()["hdf5:libero_object:pick_up_the_milk_and_place_it_in_the_basket:demo_3"]
imgs = S.read_frames(e["id"], "top", [0, 10, 20])   # unified 256x256 uint8 frames (vc.frames), cam "top" / "wrist"
qs = Q.load("demo_gx", "val", "done")                # query files data/queries/<set>_<role>_<type>.jsonl
parts = PR.prompt(qs[0], "answer")                   # [("text", str) | ("image", (episode, cam, frame))]
# training queries: Q.done_queries(e, ...), Q.sub_queries(e, ref, ...) build queries with the same rules;
# the reference demo of a task: E.reference_demo(suite, task, demo)
res = SC.score_method("my_method")                   # reads outputs/predictions/my_method/<query file>.jsonl
SC.write_metrics(res, "outputs/metrics/my_method.json")
SC.paired("a", "b", "rollout", "test_unseen", "auc_end", root_a=..., root_b=..., theta_a=..., theta_b=...)
```

Prediction files: one line per query, `{"qid": ..., "score": ...}`; methods with their own boundary readout may add
`<set>_<role>_episodes.jsonl` with `{"episode", "det": [...], "progress": {"t": p}}`.

Environments: `env.sh` (policy rollouts, `conda_envs/openpi`, read only), `env_vlm.sh` (zero-shot VLMs, `envs/vlm`).
Tests: `python -m pytest -p no:cacheprovider tests/` (in `env.sh`).
