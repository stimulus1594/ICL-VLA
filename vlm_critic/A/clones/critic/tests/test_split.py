"""Held-out split (GOAL.md 6, M1): nothing of S1, S2, O1, O2 and no demo 45-49 can enter training.

Checks the split rule itself, the split stored in every feature file (via the bank's episode table) and the episode
pools the training sampler actually draws from (crit.train.Sampler).
"""

from __future__ import annotations

import os

import pytest

from crit import data as D

BANK_READY = os.path.exists(f"{D.FEAT_ROOT}/bank/episodes.json")


def test_heldout_tasks_are_the_four_named_ones():
    h = D.heldout_tasks()
    names = {v: t for (s, t), v in h.items()}
    assert set(names) == {"S1", "S2", "O1", "O2"}
    assert "on_the_cookie_box" in names["S1"]
    assert "next_to_the_plate" in names["S2"]
    assert "milk" in names["O1"]
    assert "tomato_sauce" in names["O2"]
    assert {s for (s, t) in h} == {"libero_spatial", "libero_object"}


def test_split_rule():
    s1 = D.task_map()["libero_spatial"][3]
    other = D.task_map()["libero_spatial"][0]
    for k in range(50):
        assert D.split_of("hdf5", "libero_spatial", s1, f"demo_{k}") == "test_unseen"
        assert D.split_of("minhao", "libero_spatial", s1, f"demo_{k}_b29_anchor") == "test_unseen"
        exp = "test_seen" if k >= 45 else "train"
        assert D.split_of("hdf5", "libero_spatial", other, f"demo_{k}") == exp
        assert D.split_of("minhao", "libero_spatial", other, f"demo_{k}_h29") == exp
    for r in range(20):
        assert D.split_of("gxllll", "libero_spatial", s1, "ep000000", gx_rank=r) == "test_unseen"
        assert D.split_of("gxllll", "libero_spatial", other, "ep000000", gx_rank=r) == ("test_seen" if r % 5 == 0 else "train")


@pytest.mark.skipif(not BANK_READY, reason="feature bank not built yet")
def test_bank_roles_and_training_pools():
    import torch

    from crit.bank import Bank
    from crit.train import Config, Sampler

    bank = Bank(device="cpu", load_feat=False)
    for e in bank.eps:
        held = D.is_heldout_task(e["suite"], e["task"])
        if e["role"] in ("train", "val"):
            assert not held, e
            if e["source"] in ("hdf5", "minhao"):
                assert e["demo"] not in D.HELDOUT_DEMOS, e
            else:
                assert e["rank"] % 5 != 0, e
        if held:
            assert e["role"] == "test_unseen", e
        if e["source"] in ("hdf5", "minhao") and e["demo"] in D.HELDOUT_DEMOS:
            assert e["role"].startswith("test"), e
    smp = Sampler(bank, "train", Config(), torch.Generator().manual_seed(0))
    ids = set()
    for p in smp.pools:
        ids |= set(p.tolist())
    if smp.groups is not None:
        ids |= set(smp.groups.reshape(-1).tolist())
    ids |= set(x for x in smp.task_demos.reshape(-1).tolist() if x >= 0)
    assert ids
    for i in ids:
        e = bank.eps[i]
        assert e["role"] == "train", e
        assert not D.is_heldout_task(e["suite"], e["task"]), e
        if e["source"] in ("hdf5", "minhao"):
            assert e["demo"] not in D.HELDOUT_DEMOS and e["demo"] not in D.VAL_DEMOS, e
    # every source and every training task with data is represented
    assert {bank.eps[i]["source"] for i in ids} == {"hdf5", "gxllll", "minhao"}
    n_train_tasks = len({(bank.eps[i]["suite"], bank.eps[i]["task"]) for i in ids})
    assert n_train_tasks == 126
