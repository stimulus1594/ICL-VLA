"""Per-trial reset of the policy server (GOAL.md 4.3): two consecutive trials (episodes) each start at the first
subtask and retrieve anew. The server's session logic (iv.server.IciBackend.ainfer) runs with stand-ins for the
vLLM engines and the RD-Encoder. VLM environment (imports vllm.SamplingParams):

  python -m pytest -p no:cacheprovider -q tests/test_server_session.py
"""

from __future__ import annotations

import asyncio
import types

import numpy as np

from iv import server as srv


class Out:
    def __init__(self, text, token_ids, probs):
        lp = [{t: types.SimpleNamespace(logprob=float(np.log(p)))} for t, p in zip(token_ids, probs)]
        self.outputs = [types.SimpleNamespace(text=text, token_ids=token_ids, logprobs=lp, finish_reason="stop")]
        self.prompt_token_ids = [0] * 10


class StubPolicy:
    def __init__(self, prob):
        self.prob = prob
        self.prompts = []

    async def generate(self, prompt, sp, request_id):
        self.prompts.append(prompt)
        txt = " ".join(["500"] * 175)
        ids = []
        for ch in txt:
            ids.append(220 if ch == " " else 15 + int(ch))
        yield Out(txt, ids, [self.prob] * len(ids))


class StubPlanner:
    def __init__(self, answer="yes"):
        self.answer = answer
        self.calls = 0

    async def generate(self, prompt, sp, request_id):
        self.calls += 1
        yield Out(self.answer, [1], [0.9])


class StubEncoder:
    def embed(self, items, batch_size=1):
        return np.ones((len(items), 4), np.float32) / 2.0


def make_backend(prob=0.9, threshold=0.65, answer="yes"):
    from iv.policy_data import Corpus

    b = object.__new__(srv.IciBackend)
    b.a = types.SimpleNamespace(threshold=threshold, min_new_tokens=0)
    b.thresholds = {"r3": threshold}
    b.corpus = Corpus()
    b.stats = b.corpus.stats
    b.max_new_tokens = 890
    b.policies = {"r3": StubPolicy(prob)}
    b.processors = {"r3": types.SimpleNamespace(apply_chat_template=lambda m, tokenize, add_generation_prompt: "x")}
    b.plan_processor = b.processors["r3"]
    b.digit_ids = set(range(15, 25))
    b.allowed = sorted(b.digit_ids | {220, 151645})
    b.encoder = StubEncoder()
    b.lib_ids = [d["id"] for d in b.corpus.demos if d["split"] in ("library", "held_out")]
    b.lib_emb = {i: np.random.default_rng(i).normal(size=4).astype(np.float32) for i in b.lib_ids}
    b.splits = b.corpus.splits
    b.lib_cache, b.decomp_cache = {}, {}
    b.planner = StubPlanner(answer)
    import threading

    b.lock = threading.Lock()
    return b


def req(episode, query, task_index=30, gt=-1, planner="vlm", library="train"):
    task = {30: "pick up the black bowl next to the cookie box and place it on the plate",
            25: "pick up the milk and place it in the basket"}[task_index]
    return {"observation/image": np.zeros((224, 224, 3), np.uint8),
            "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
            "observation/state": np.zeros(8), "prompt": task, "task_index": task_index, "episode": episode,
            "step": 25 * query, "query": query, "cell": {"model": "r3", "library": library, "planner": planner},
            "gt_subtask": gt}


def run(b, s, r):
    return asyncio.run(b.ainfer(s, r))


def test_two_trials_each_start_at_the_first_subtask_and_retrieve_anew():
    b = make_backend()
    s = b.new_session()
    infos = []
    for q in range(4):
        infos.append(run(b, s, req(0, q))["info"])
    assert infos[0]["pointer"] == 0 and infos[0]["retrieved_now"] and infos[0]["retrieve_reason"] == ["first"]
    assert infos[0]["plan_source"].startswith("episode")
    assert infos[1]["pointer"] == 1 and infos[1]["retrieve_reason"] == ["t_sub"]  # planner said yes
    assert infos[-1]["pointer"] == infos[0]["n_subtasks"] - 1
    # next trial: a new episode number
    i2 = run(b, s, req(1, 0))["info"]
    assert i2["pointer"] == 0 and i2["retrieved_now"] and i2["retrieve_reason"] == ["first"]
    assert i2["t_sub"] == infos[0]["t_sub"] and "plan" in i2
    # no planner call on the first query of an episode, none once the pointer is at the last subtask
    assert b.planner.calls == infos[0]["n_subtasks"] - 1


def test_low_confidence_triggers_retrieval_and_resets_with_the_episode():
    b = make_backend(prob=0.5, answer="no")
    s = b.new_session()
    i0 = run(b, s, req(0, 0))["info"]
    assert abs(i0["confidence"] - 0.5) < 1e-6
    i1 = run(b, s, req(0, 1))["info"]
    assert i1["pointer"] == 0 and i1["retrieve_reason"] == ["confidence"]
    i2 = run(b, s, req(1, 0))["info"]
    assert i2["retrieve_reason"] == ["first"]  # the last confidence of the previous episode is forgotten
    # the model's own threshold (--model_threshold) decides: 0.5 is not below 0.4
    b = make_backend(prob=0.5, answer="no")
    b.thresholds = {"r3": 0.4}
    s = b.new_session()
    run(b, s, req(0, 0))
    i1 = run(b, s, req(0, 1))["info"]
    assert i1["retrieve_reason"] == [] and not i1["retrieved_now"] and i1["threshold"] == 0.4


def test_ground_truth_pointer_never_goes_back():
    b = make_backend(answer="no")
    s = b.new_session()
    p = [run(b, s, req(0, q, task_index=25, gt=g, planner="gt", library="L1"))["info"]["pointer"]
         for q, g in enumerate([0, 1, 0, 2, 5])]
    assert p == [0, 1, 1, 2, 2]
    assert b.planner.calls == 0
    i = run(b, s, req(1, 0, task_index=25, gt=0, planner="gt", library="L1"))["info"]
    assert i["pointer"] == 0 and i["retrieve_reason"] == ["first"]


def test_held_out_l1_retrieves_only_from_its_library():
    b = make_backend()
    s = b.new_session()
    i = run(b, s, req(0, 0, task_index=25, planner="vlm", library="L1"))["info"]
    allowed = set(b.library_ids("L1", 25)[0].tolist())
    assert all(r["id"] in allowed for r in i["retrieved"])
    assert all(r["split"] == "library" or (r["task_index"] == 25 and r["episode"] == b.splits["tasks"]["25"]["L1"][0])
               for r in i["retrieved"])
