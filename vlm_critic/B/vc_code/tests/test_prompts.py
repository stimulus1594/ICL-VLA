"""Prompt construction and readouts of vc.prompts (GOAL.md 3.4) on synthetic inputs."""

from __future__ import annotations

import importlib.util
import math
import os

from vc import prompts as PR


def _run_vlm():
    spec = importlib.util.spec_from_file_location("run_vlm", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                        "run_vlm.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_yes_prob():
    lp = {"Yes": math.log(0.6), "yes": math.log(0.1), "No": math.log(0.2), "The": math.log(0.1)}
    assert abs(PR.yes_prob(lp) - 0.7 / 0.9) < 1e-12
    assert PR.yes_prob({"The": 0.0}) is None


def test_answer_position_and_prob():
    m = _run_vlm()
    toks = ["<think>", "ok", "</think>", "<", "answer", ">", "yes", "</", "answer", ">"]
    tops = [{} for _ in toks]
    tops[6] = {"yes": math.log(0.8), "no": math.log(0.2)}
    pos, p = m.answer_prob(toks, tops)
    assert pos == 6 and abs(p - 0.8) < 1e-12
    toks2 = ["<answer>", " no", "</answer>"]
    tops2 = [{}, {" no": math.log(0.9), " yes": math.log(0.1)}, {}]
    pos, p = m.answer_prob(toks2, tops2)
    assert pos == 1 and abs(p - 0.1) < 1e-12
    # answer glued to the tag's last token: alternatives at that position are read with the same prefix
    toks3 = ["<answer", ">yes", "</answer>"]
    tops3 = [{}, {">yes": math.log(0.7), ">no": math.log(0.3)}, {}]
    pos, p = m.answer_prob(toks3, tops3)
    assert pos == 1 and abs(p - 0.7) < 1e-12
    assert m.answer_prob(["<think>", "long"], [{}, {}]) == (None, None)


def test_prompts_reference_query_frames():
    q = {"type": "done", "episode": "e", "instruction": "do it", "top": [0, 3, 7], "wrist": [7]}
    parts = PR.prompt(q, "answer")
    imgs = [p[1] for p in parts if p[0] == "image"]
    assert imgs == [("e", "top", 0), ("e", "top", 3), ("e", "top", 7), ("e", "wrist", 7)]
    assert parts[-1][1].endswith(PR.ANSWER_LINE)
    assert PR.prompt(q, "reason")[-1][1].endswith(PR.REASON_LINE)
    s = {"type": "sub", "episode": "e", "ref_episode": "r", "instruction": "do it", "subtask_text": "x is in y",
         "ref_top": [5], "ref_wrist": [5], "top": [0, 2, 7], "wrist": [7]}
    imgs = [p[1] for p in PR.prompt(s, "answer") if p[0] == "image"]
    assert imgs == [("r", "top", 5), ("r", "wrist", 5), ("e", "top", 0), ("e", "top", 2), ("e", "top", 7), ("e", "wrist", 7)]


def test_other_readouts():
    t = "Frame 1: Frame Description: a, Task Completion Percentage: 10%\nFrame 2: Frame Description: b, Task Completion Percentage: 55.5%"
    assert PR.gvl_parse(t, 3) == [10.0, 55.5, None]
    assert PR.sole_parse("<think>x</think><answer>42%</answer>") == 42.0
    assert PR.sole_parse("<answer>250</answer>") == 100.0 and PR.sole_parse("no tags") is None
    e = PR.roboreward_expectation({"1": math.log(0.5), " 5": math.log(0.5), "x": 0.0})
    assert abs(e - 3.0) < 1e-12
