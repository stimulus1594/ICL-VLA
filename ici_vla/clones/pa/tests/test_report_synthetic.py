"""Synthetic end-to-end test of lib/pc_numbers.py and lib/pc_report.py (plain Python, no GPU):

  PYTHONPATH=$PA/lib python3 -m pytest -s -p no:cacheprovider tests/test_report_synthetic.py

Builds, in a temporary directory, every M3 cell of GOAL.md 5 part A from the smoke-test result files (outputs/smoke:
the 2 trials repeated to 50, model / step / instruction fields set per cell, trial outcomes set from a fixed pattern)
and the two official-client jobs, then runs check, numbers, report and done with the module paths pointed there.
Checks that the counts, McNemar pairs, paper comparison and destination rules come out as constructed.
"""

from __future__ import annotations

import copy
import json
import pathlib

import pytest

import pc_numbers as N
import pc_report as R

SMOKE = N.OUT / "smoke"


def pattern(model: str, step: int, instr: str, key: str) -> list[bool]:
    """Successes per init state: a32 true at 29999 succeeds on the first k init states, a40 on the first k + 5."""
    base = {"S1": 30, "S2": 5, "O1": 20, "O2": 40, "TS1": 45, "TS2": 40, "TO1": 42, "TO2": 38}[key]
    if instr != "true":
        base = 3
    if step != N.FINAL:
        base //= 2
    k = min(50, base + (5 if model == "a40" else 0))
    return [i < k for i in range(50)]


def make_cell(root: pathlib.Path, model: str, step: int, instr: str, key: str) -> None:
    src = SMOKE / "a32" / "199" / "true" / "libero_object" / "task_05"
    r = json.loads(src.with_suffix(".json").read_text())
    lay = json.loads(src.with_suffix(".layout.json").read_text())
    suite, tid = N.TASKS[key]
    succ = pattern(model, step, instr, key)
    lay["texture_colorspace"] = N.TEXTURES[suite]
    r["suite"], r["task_id"], r["num_trials"], r["num_success"] = suite, tid, 50, sum(succ)
    r["trials"] = []
    lay["trials"] = []
    for i in range(50):
        t = copy.deepcopy(json.loads(src.with_suffix(".json").read_text())["trials"][i % 2])
        t.update(trial=i, init_state=i, success=succ[i], steps=100 if succ[i] else 280)
        r["trials"].append(t)
        x = copy.deepcopy(json.loads(src.with_suffix(".layout.json").read_text())["trials"][i % 2])
        x.update(init_state=i, done=succ[i], policy_steps=101 if succ[i] else 280)
        if key in N.OBJ:
            # nearest: the target for true, butter for butter, chocolate pudding for empty (O2) / the target (O1)
            near = {"true": N.TARGET[key], "butter": N.BUTTER_OBJ, "empty": "chocolate_pudding_1"}[instr]
            if x.get("first_close"):
                x["first_close"]["dist_objects_now"] = {o: (0.01 if o == near else 0.3) for o in
                                                        x["first_close"]["dist_objects_now"]}
                x["first_close"]["dist_objects_now"]["basket_1"] = 0.001  # the basket never counts
        lay["trials"].append(x)
    a = r["args"]
    a.update(model=model, config=f"pc_{model}", step=step, instruction=instr, num_trials=50, suite=suite,
             task_ids=str(tid), checkpoint=str(N.PA / "checkpoints" / f"pc_{model}" / "run" / str(step)),
             pa_version="pc_a_m1", server_pa_version="pc_a_m1")
    prompt = {"true": None, "butter": N.BUTTER, "empty": ""}[instr]
    r["prompt"] = f"language of {key}"
    prompt = r["prompt"] if prompt is None else prompt
    a["instruction_prompt"] = prompt
    n_inf = sum(t["num_inferences"] for t in r["trials"])
    d = r["demo"]
    d.update(prompt_sent=prompt, server_prompts={prompt: n_inf}, server_steps={str(step): n_inf}, num_inferences=n_inf)
    d["server"]["step"] = step
    out = N.cell_path(model, step, instr, key, root / "eval")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r))
    out.with_suffix(".layout.json").write_text(json.dumps(lay))


def make_official(root: pathlib.Path, suite: str) -> None:
    src = SMOKE / "official_client" / "a32" / "libero_object"
    r = json.loads(src.with_suffix(".json").read_text())
    e = json.loads(src.with_suffix(".episodes.json").read_text())
    r["config"].update(task_suite_name=suite, num_trials_per_task=50)
    eps, tasks = [], {}
    keys = {v: k for k, v in N.TASKS.items()}
    for t in r["per_task_results"]:
        key = keys.get((suite, t["task_id"]))
        lang = f"language of {key}" if key else f"{suite} task {t['task_id']}"
        succ = pattern("a32", N.FINAL, "true", key) if key else [i < 25 for i in range(50)]
        succ = [not s if i in (0, 1) else s for i, s in enumerate(succ)]  # two discordant pairs per task
        t.update(task_description=lang, episodes=50, successes=sum(succ), success_rate=sum(succ) / 50)
        eps += [{"task": lang, "episode": i, "success": s, "replay_frames": 100} for i, s in enumerate(succ)]
        tasks[lang] = {"num_inferences": 1000, "server_prompts": {lang: 1000}, "server_steps": {str(N.FINAL): 1000},
                       "request_fields": sorted(["observation/image", "observation/wrist_image", "observation/state",
                                                 "prompt"])}
    r["summary"].update(total_episodes=500, total_successes=sum(x["success"] for x in eps))
    e.update(num_episodes=500, episodes=eps)
    e["server"]["tasks"] = tasks
    e["server"]["metadata"].update(step=N.FINAL, pa_version="pc_a_m1")
    out = root / "eval" / "official_client" / "a32" / f"{suite}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r))
    out.with_suffix(".episodes.json").write_text(json.dumps(e))


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    if not (SMOKE / "a32" / "199" / "true" / "libero_object" / "task_05.json").exists():
        pytest.skip("needs the M1 smoke results")
    root = tmp_path_factory.mktemp("report")
    for c in N.m3_cells():
        make_cell(root, *c)
    for s in N.SUITES:
        make_official(root, s)
    (root / "report").mkdir()
    for f in ("config_diff.json", "norm_stats_compare.json"):
        if (N.REPORT / f).exists():
            (root / "report" / f).write_text((N.REPORT / f).read_text())
    saved = (N.OUT, N.EVAL, N.OC, N.REPORT, R.OUT, R.REPORT)
    N.OUT, N.EVAL, N.OC, N.REPORT = root, root / "eval", root / "eval" / "official_client", root / "report"
    R.OUT, R.REPORT = root, root / "report"
    N.git = lambda *a: "pc_a_m1" if a and a[0] == "describe" else ""
    N.train_numbers = lambda: {}
    yield root
    N.OUT, N.EVAL, N.OC, N.REPORT, R.OUT, R.REPORT = saved


def test_check(tree):
    res = N.cmd_check(None)
    bad = {k: v["problems"] for k, v in res["cells"].items() if not v["ok"]}
    assert not bad, list(bad.items())[:3]
    assert all(v["ok"] for v in res["official_client"].values()), res["official_client"]


def test_numbers_and_report(tree):
    nb = N.cmd_numbers(None)
    C = nb["cells"]
    assert C["a32/29999/true/O2"]["k"] == 40 and C["a40/29999/true/O2"]["k"] == 45
    g = nb["groups"]["a32/29999"]
    assert g["Object"]["k"] == 60 and g["Spatial"]["k"] == 35 and nb["gate"]["a32"]["k"] == 165
    o = nb["a40_vs_a32"]["29999"]["Object"]
    assert (o["a"], o["b"], o["n10"], o["n01"], o["diff"]) == (70, 60, 10, 0, 10)
    assert o["verdict"] == "不确定" and abs(o["p"] - 2 / 2 ** 10) < 1e-12
    assert nb["vs_paper"]["a32"]["Object"]["result"] == "和论文一致"  # 60/100, paper 63
    assert nb["vs_paper"]["a32"]["S2"]["result"] == "高于论文"      # 5/50, paper 0
    w = nb["where"]["a32/O2"]
    assert w["by_instruction"]["true"]["nearest_target"] == w["by_instruction"]["true"]["n"] == 50
    assert w["rule"]["conclusion"] == "按物体名找目标"
    vo = nb["official"]["vs_ours"]["O2"]
    assert (vo["official_k"], vo["ours_k"], vo["n10"], vo["n01"]) == (38, 40, 0, 2)
    R.cmd_report(None)
    md = (tree / "report" / "REPORT_A.md").read_text()
    for s in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert s in md
    R.cmd_done(None)
    done = json.loads((tree / "DONE_A.json").read_text())
    assert len(done["cells"]) == 40 and len(done["official_client"]) == 2 and done["checks_all_ok"]
