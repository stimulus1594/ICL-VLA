"""E5.1 context banks of the control cells (latent_e51/GOAL_train.md section 1.7).

  python -m e51_bank    -> outputs/bank/e51t_ca/<cond>/<suite>/task_XX.json for every e51t_ca cell,
                           outputs/bank/e51t_cb/<cond>/<suite>/task_XX.json for every e51t_cb cell,
                           outputs/report/e51_bank.json (rules, sources, counts)

Run it once the e51t_h cells and the L1 e51t_or cells have results: the contexts are their attempt-1 arrays, written
by --save_context 1 into the states files (prefix a1_context; multi_attempt.context_arrays). A bank maps every init
state of its cell to an entry {npz (relative to the repository), prefix, cell (source), init_state, attempt 1, branch
None, success, ...}; the runner's --context_bank gives that attempt to HistoryPolicy.set_context_arrays before attempt
2 (whatever its outcome).

(a) another scene's attempt (e51t_ca), the latent variable of that scene has nothing to do with this one's:
  L1 group G, init state i: i' = rng.choice(G's other test init states), rng = np.random.default_rng([GROUP_NUMBER[G],
      i]) (GROUP_NUMBER: position in latent.GROUPS, bowl 0, switch 1, wine 2); the context is attempt 1 of the H cell
      at i'. Attempt 1 is the same in the H cells of all hidden goals of G (the hidden goal is not an input; checked
      by e51t_checks), so the bank takes the first candidate's H cell and every hidden goal of i gets the same entry.
      The entry records the candidate that attempt completed (l1 selected, None: none), so the analysis can split by
      "the context completed this scene's hidden goal or not".
  L2 task (suite, task id), init state i: one of the failed attempt-1 records of the task's H cells at another test
      init state, over the 5 angles (candidates in the order angle, init state), drawn uniformly with
      np.random.default_rng([SUITE_CODE[suite], task id, i]); the same entry for the 5 angles of (task, i), so it has
      nothing to do with this scene's theta.
(b) a success as context (e51t_cb, L1 only; the plan's "swap of the success / failure labels"): the oracle's attempt
  of the same scene and hidden goal (e51t_or/l1h_<G>_<g>, init state i, attempt 1: B0 with the hidden goal's
  instruction, judge hidden). If it did not succeed, the entry has npz None: the runner gives the empty context, the
  analysis drops the scene and the report gives their number.
Generating the banks twice gives the same files (no other randomness).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import time

import numpy as np

import cells as C
import latent
import multi_attempt as M

LL = C.LL
REP = LL / "outputs/report"
GROUP_NUMBER = {g: n for n, g in enumerate(latent.GROUPS)}
PREFIX = "a1_context"
RULES = {"a": "another scene's attempt 1 of the H model (L1: default_rng([group number, i]).choice(the group's other "
              "test init states), the same entry for every hidden goal; L2: default_rng([SUITE_CODE, task id, i]) "
              "uniform over the failed attempt-1 records of the task's H cells at other init states, 5 angles, the "
              "same entry for every angle)",
         "b": "the oracle's attempt 1 of the same scene and hidden goal; npz None (empty context) if it did not "
              "succeed"}


def load(path) -> dict:
    return json.loads(path.read_text())


def test_inits(cond: str) -> list[int]:
    off, n = C.e51t_inits(cond)
    return list(range(off, off + n))


def source_entry(cell: str, tr: dict) -> dict:
    """Attempt 1 of one init state of an e51t_h / e51t_or result as a bank entry."""
    a = tr["attempts"][0]
    if a["attempt"] != 1 or not tr.get("states_file"):
        raise ValueError(f"{cell} init {tr['init_state']}: no attempt 1 / states file")
    npz = C.result_path(cell).parent / tr["states_file"]
    with np.load(npz) as z:
        missing = [k for k in M.CONTEXT_KEYS if f"{PREFIX}_{k}" not in z.files]
    if missing:
        raise ValueError(f"{npz}: no {PREFIX}_{missing} (the cell needs --save_context 1)")
    e = {"npz": str(npz.relative_to(LL)), "prefix": PREFIX, "cell": cell, "init_state": tr["init_state"], "attempt": 1,
         "branch": None, "success": bool(a["success"]), "steps": a["steps"], "scene": a["scene"]}
    if "l1" in a:
        e["completed"] = a["l1"]["selected"]
        e["outcome"] = a["l1"]["outcome"]
    if "l2" in a:
        e["theta_deg"] = a["l2"]["theta_deg"]
    return e


def results(cells: list[str]) -> dict[str, dict]:
    missing = [c for c in cells if not C.result_path(c).exists()]
    if missing:
        raise FileNotFoundError(f"no result yet: {missing[:5]} ({len(missing)} cells)")
    return {c: load(C.result_path(c)) for c in cells}


def by_init(d: dict) -> dict[int, dict]:
    return {tr["init_state"]: tr for tr in d["trials"]}


def bank_a_l1(group: str) -> dict[int, dict]:
    """init state -> entry, the same for every hidden goal of the group."""
    keys = [k for k, _ in latent.GROUPS[group]["candidates"]]
    src = C.e51t_cells("h")
    src = next(c for c in src if C.parse(c)[1] == f"l1h_{group}_{keys[0]}")
    trials = by_init(results([src])[src])
    inits = test_inits(f"l1h_{group}_{keys[0]}")
    out = {}
    for i in inits:
        others = [j for j in inits if j != i]
        j = int(np.random.default_rng([GROUP_NUMBER[group], i]).choice(others))
        e = source_entry(src, trials[j])
        e["rule"] = f"a: L1 default_rng([{GROUP_NUMBER[group]}, {i}]).choice(other test init states of {group})"
        out[i] = e
    return out


def bank_a_l2(suite: str, tid: int) -> dict[int, dict]:
    """init state -> entry, the same for the 5 angles of (task, init state)."""
    cl = [c for c in C.e51t_cells("h") if C.parse(c)[2:] == (suite, tid) and C.parse(c)[1].startswith("l2_t")]
    res = results(cl)
    thetas = sorted(int(C.parse(c)[1][4:]) for c in cl)
    cl = sorted(cl, key=lambda c: int(C.parse(c)[1][4:]))
    inits = test_inits("l2_t%02d" % thetas[0])
    fails = [(c, tr) for c in cl for tr in sorted(res[c]["trials"], key=lambda t: t["init_state"])
             if not tr["attempts"][0]["success"]]
    out = {}
    for i in inits:
        cand = [(c, tr) for c, tr in fails if tr["init_state"] != i]
        if not cand:
            raise ValueError(f"{suite} {tid}: no failed attempt 1 at another init state than {i}")
        k = int(np.random.default_rng([M.SUITE_CODE[suite], tid, i]).integers(len(cand)))
        e = source_entry(*cand[k])
        e["rule"] = (f"a: L2 default_rng([{M.SUITE_CODE[suite]}, {tid}, {i}]) uniform over the {len(cand)} failed "
                     f"attempt-1 records of the H cells of {suite} {tid} at other init states (angles {thetas})")
        out[i] = e
    return out


def bank_b(cell: str) -> dict[int, dict]:
    """e51t_cb cell -> init state -> the oracle's attempt of the same scene and hidden goal (or an empty entry)."""
    exp, cond, suite, tid = C.parse(cell)
    src = f"e51t_or/{cond}/{suite}/{tid}"
    trials = by_init(results([src])[src])
    out = {}
    for i in test_inits(cond):
        e = source_entry(src, trials[i])
        e["rule"] = "b: the oracle's attempt of the same scene and hidden goal"
        if not e["success"]:
            e = {"npz": None, "prefix": None, "cell": src, "init_state": i, "attempt": 1, "branch": None,
                 "success": False, "completed": e.get("completed"), "outcome": e.get("outcome"),
                 "empty": "the oracle did not succeed: empty context, dropped in the analysis", "rule": e["rule"]}
        out[i] = e
    return out


def write_bank(cell: str, entries: dict[int, dict], kind: str) -> dict:
    p = C.bank_path(cell)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {"cell": cell, "kind": kind, "rule": RULES[kind], "entries": {str(i): entries[i] for i in sorted(entries)}}
    text = json.dumps(body, indent=1)
    p.write_text(text)
    return {"bank": str(p.relative_to(LL)), "sha1": hashlib.sha1(text.encode()).hexdigest(), "entries": len(entries),
            "empty": sum(e["npz"] is None for e in entries.values()),
            "sources": sorted({e["cell"] for e in entries.values()})}


def build() -> dict:
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "code": M.VERSION, "banks": {}}
    a_l1 = {g: bank_a_l1(g) for g in C.E51T_L1}
    a_l2: dict[tuple, dict] = {}
    for cell in C.e51t_cells("ca"):
        exp, cond, suite, tid = C.parse(cell)
        if cond.startswith("l1h_"):
            entries = a_l1[cond.split("_")[1]]
        else:
            if (suite, tid) not in a_l2:
                a_l2[(suite, tid)] = bank_a_l2(suite, tid)
            entries = a_l2[(suite, tid)]
        if sorted(entries) != test_inits(cond):
            raise AssertionError(f"{cell}: bank init states {sorted(entries)}")
        out["banks"][cell] = write_bank(cell, entries, "a")
    for cell in C.e51t_cells("cb"):
        entries = bank_b(cell)
        out["banks"][cell] = write_bank(cell, entries, "b")
    out["cb_empty"] = {c: v["empty"] for c, v in out["banks"].items() if c.startswith("e51t_cb/")}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "e51_bank.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str]) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        r = build()
    print(json.dumps({"banks": len(r["banks"]), "cb_empty": r["cb_empty"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
