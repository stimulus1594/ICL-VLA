"""Known-stage adapter (GOAL.md section 4): per-task operation plans and one deterministic, causal state machine that
is used both offline (recorded demo states, psr.signals) and in closed loop (live simulation, psr.adapter).

  python -m psr.stage          # data/plans.json, data/stages.npz, data/stages_report.json

Stage = (stage_type, subtask_text, subtask_slot). stage_type is one of GRASP / PLACE / OPEN / CLOSE / TURN_ON /
TURN_OFF / DONE; subtask_text a short instruction made only of the task instruction's own words (e.g. "pick up the
milk"); subtask_slot the operation's index in the task's static plan (analysis only). Nothing else (object poses,
grasp points, demo frame, progress, future states or actions) is part of the stage.

Plans (static, GOAL.md 4.2 item 5):
  - training tasks: StepLabeler's event analysis (eicl.libero_subtasks.demo_events / canonical_implicit / assemble_subtasks,
    vendored, unchanged) over the task's LIBRARY episodes only; the plan is the most frequent operation sequence; goal
    predicates already true at the first frame make no operation; On / In objects that are never grasped (pushed)
    make a PLACE without GRASP; implicit articulation steps in >= 60% of the library demos become OPEN / CLOSE /
    TURN_ON / TURN_OFF. Order variation, implicit steps and initially satisfied predicates are recorded.
  - held-out tasks: the fixed structure GRASP(target) -> PLACE(target) -> DONE from the goal predicate, no demo used.

State machine, fed once per step with (gripper command of the action just executed, StepLabeler signals of the state
it produced); the first update of an episode uses the settle steps' open command (-1) and the first policy frame:
  1. grasp confirmation: a pending GRASP(o) completes when (command > 0 and grasp[o]) holds for CONFIRM = 3
     consecutive steps; o becomes the held object (any pending GRASP, so another order of the objects is followed);
  2. goal confirmation: a pending PLACE / OPEN / CLOSE / TURN_ON / TURN_OFF completes when its predicate holds for 3
     consecutive steps (a PLACE also removes its pending GRASP: a placement without a confirmed grasp);
  3. fallback: while o is held and PLACE(o) is pending, grasp[o] false for RELEASE_WAIT = 10 consecutive steps
     (empty grasp after the confirmation, dropped, or released before the goal holds) puts GRASP(o) back;
  4. current operation: PLACE(held) if an object is held, else the first pending operation, else DONE (absorbing).
A close command alone never completes a GRASP, and an opened gripper alone never completes a PLACE.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json

import numpy as np

from psr import consts as C

CONFIRM = 3
RELEASE_WAIT = 10
ADAPTER_VERSION = "psr_stage_v1"
DONE_TEXT = "done"

# subtask texts: only the words of the task instruction (GOAL.md 4.1). key: (stage_type, object or region)
_OBJ_TASKS = {20: "orange juice", 21: "ketchup", 22: "cream cheese", 23: "bbq sauce", 24: "alphabet soup", 25: "milk",
              26: "salad dressing", 27: "butter", 28: "tomato sauce", 29: "chocolate pudding"}


def _texts(ti: int, instruction: str) -> dict:
    if 20 <= ti <= 29:
        x = _OBJ_TASKS[ti]
        assert instruction == f"pick up the {x} and place it in the basket", instruction
        o = {"orange juice": "orange_juice_1", "ketchup": "ketchup_1", "cream cheese": "cream_cheese_1",
             "bbq sauce": "bbq_sauce_1", "alphabet soup": "alphabet_soup_1", "milk": "milk_1",
             "salad dressing": "salad_dressing_1", "butter": "butter_1", "tomato sauce": "tomato_sauce_1",
             "chocolate pudding": "chocolate_pudding_1"}[x]
        return {("GRASP", o): f"pick up the {x}", ("PLACE", o): f"place the {x} in the basket"}
    if 30 <= ti <= 39:
        pre, post = "pick up the ", " and place it on the plate"
        assert instruction.startswith(pre) and instruction.endswith(post), instruction
        q = instruction[len(pre):-len(post)]
        return {("GRASP", "akita_black_bowl_1"): f"pick up the {q}",
                ("PLACE", "akita_black_bowl_1"): "place the black bowl on the plate"}
    table = {
        0: {("GRASP", "porcelain_mug_1"): "pick up the white mug", ("PLACE", "porcelain_mug_1"): "place the white mug on the left plate",
            ("GRASP", "white_yellow_mug_1"): "pick up the yellow and white mug",
            ("PLACE", "white_yellow_mug_1"): "place the yellow and white mug on the right plate"},
        1: {("GRASP", "porcelain_mug_1"): "pick up the white mug", ("PLACE", "porcelain_mug_1"): "place the white mug on the plate",
            ("GRASP", "chocolate_pudding_1"): "pick up the chocolate pudding",
            ("PLACE", "chocolate_pudding_1"): "place the chocolate pudding to the right of the plate"},
        2: {("GRASP", "white_yellow_mug_1"): "pick up the yellow and white mug",
            ("PLACE", "white_yellow_mug_1"): "place the yellow and white mug in the microwave",
            ("CLOSE", "microwave_1"): "close the microwave"},
        3: {("TURN_ON", "flat_stove_1"): "turn on the stove", ("GRASP", "moka_pot_1"): "pick up the moka pot",
            ("PLACE", "moka_pot_1"): "place the moka pot on the stove"},
        4: {("GRASP", "alphabet_soup_1"): "pick up the alphabet soup", ("PLACE", "alphabet_soup_1"): "place the alphabet soup in the basket",
            ("GRASP", "cream_cheese_1"): "pick up the cream cheese box", ("PLACE", "cream_cheese_1"): "place the cream cheese box in the basket"},
        5: {("GRASP", "alphabet_soup_1"): "pick up the alphabet soup", ("PLACE", "alphabet_soup_1"): "place the alphabet soup in the basket",
            ("GRASP", "tomato_sauce_1"): "pick up the tomato sauce", ("PLACE", "tomato_sauce_1"): "place the tomato sauce in the basket"},
        6: {("GRASP", "moka_pot_2"): "pick up one moka pot", ("PLACE", "moka_pot_2"): "place the moka pot on the stove",
            ("GRASP", "moka_pot_1"): "pick up the other moka pot", ("PLACE", "moka_pot_1"): "place the other moka pot on the stove",
            ("TURN_ON", "flat_stove_1"): "turn on the stove"},
        7: {("GRASP", "cream_cheese_1"): "pick up the cream cheese box", ("PLACE", "cream_cheese_1"): "place the cream cheese box in the basket",
            ("GRASP", "butter_1"): "pick up the butter", ("PLACE", "butter_1"): "place the butter in the basket"},
        8: {("GRASP", "akita_black_bowl_1"): "pick up the black bowl",
            ("PLACE", "akita_black_bowl_1"): "place the black bowl in the bottom drawer of the cabinet",
            ("CLOSE", "white_cabinet_1_bottom_region"): "close the bottom drawer of the cabinet",
            ("OPEN", "white_cabinet_1_bottom_region"): "open the bottom drawer of the cabinet"},
        9: {("GRASP", "black_book_1"): "pick up the book", ("PLACE", "black_book_1"): "place the book in the back compartment of the caddy"},
        10: {("GRASP", "akita_black_bowl_1"): "pick up the bowl", ("PLACE", "akita_black_bowl_1"): "place the bowl on the plate"},
        11: {("GRASP", "wine_bottle_1"): "pick up the wine bottle", ("PLACE", "wine_bottle_1"): "place the wine bottle on the rack"},
        12: {("OPEN", "wooden_cabinet_1_top_region"): "open the top drawer", ("GRASP", "akita_black_bowl_1"): "pick up the bowl",
             ("PLACE", "akita_black_bowl_1"): "place the bowl inside the top drawer"},
        13: {("GRASP", "cream_cheese_1"): "pick up the cream cheese", ("PLACE", "cream_cheese_1"): "place the cream cheese in the bowl"},
        14: {("GRASP", "wine_bottle_1"): "pick up the wine bottle", ("PLACE", "wine_bottle_1"): "place the wine bottle on top of the cabinet"},
        15: {("GRASP", "plate_1"): "pick up the plate", ("PLACE", "plate_1"): "push the plate to the front of the stove"},
        16: {("TURN_ON", "flat_stove_1"): "turn on the stove"},
        17: {("GRASP", "akita_black_bowl_1"): "pick up the bowl", ("PLACE", "akita_black_bowl_1"): "place the bowl on the stove"},
        18: {("GRASP", "akita_black_bowl_1"): "pick up the bowl", ("PLACE", "akita_black_bowl_1"): "place the bowl on top of the cabinet"},
        19: {("OPEN", "wooden_cabinet_1_middle_region"): "open the middle drawer of the cabinet"},
    }
    return table[ti]


@dataclasses.dataclass(frozen=True)
class Op:
    """One operation of a plan. kind 'goal': predicate = goal predicate index (pred_index); kind 'aux': the tracked
    articulation / switch predicate aux_index (negated for CLOSE / TURN_OFF). GRASP has neither (object only)."""
    slot: int
    stage_type: str
    obj: str
    text: str
    pred_kind: str | None = None  # 'goal' | 'aux' | None (GRASP)
    pred_index: int | None = None
    negate: bool = False

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def ops_from_json(lst) -> list[Op]:
    return [Op(**d) for d in lst]


class StageMachine:
    """The causal adapter. update(cmd, preds, grasps, aux) after every step -> current Op (or the DONE op)."""

    def __init__(self, plan: list[Op], moved: list[str]):
        self.plan = list(plan)
        self.moved = list(moved)
        self.done_op = Op(slot=len(plan), stage_type="DONE", obj="", text=DONE_TEXT)
        self.reset()

    def reset(self) -> None:
        self.pending = [op.slot for op in self.plan]
        self.held: str | None = None
        self.grasp_run = collections.Counter()
        self.goal_run = collections.Counter()
        self.release_run = 0
        self.t = -1
        self.events: list[dict] = []
        self.cur = self._current()

    def _op(self, slot: int) -> Op:
        return self.plan[slot]

    def _pending_ops(self, st: str, obj: str | None = None) -> list[int]:
        return [s for s in self.pending if self.plan[s].stage_type == st and (obj is None or self.plan[s].obj == obj)]

    def _pred(self, op: Op, preds, aux) -> bool:
        v = bool(preds[op.pred_index]) if op.pred_kind == "goal" else bool(aux[op.pred_index])
        return (not v) if op.negate else v

    def _current(self) -> Op:
        if self.held is not None:
            pl = self._pending_ops("PLACE", self.held)
            if pl:
                return self._op(pl[0])
        return self._op(self.pending[0]) if self.pending else self.done_op

    def update(self, cmd: float, preds, grasps, aux) -> Op:
        self.t += 1
        t = self.t
        closing = float(cmd) > 0
        # 1. grasp confirmation (any pending GRASP)
        for s in self._pending_ops("GRASP"):
            o = self.plan[s].obj
            j = self.moved.index(o)
            self.grasp_run[o] = self.grasp_run[o] + 1 if (closing and bool(grasps[j])) else 0
            if self.grasp_run[o] >= CONFIRM and (self.held is None or self.held == o):
                was_first = self.pending[0] == s
                self.pending.remove(s)
                self.held = o
                self.release_run = 0
                self.grasp_run.clear()
                self.events.append({"t": t, "event": "grasp", "slot": s, "object": o, "in_order": was_first})
                break
        # 2. goal confirmation (any pending predicate operation)
        for s in [s for s in self.pending if self.plan[s].stage_type != "GRASP"]:
            op = self.plan[s]
            self.goal_run[s] = self.goal_run[s] + 1 if self._pred(op, preds, aux) else 0
            if self.goal_run[s] >= CONFIRM:
                self.pending.remove(s)
                ev = {"t": t, "event": "goal", "slot": s, "stage_type": op.stage_type, "object": op.obj}
                if op.stage_type == "PLACE":
                    g = self._pending_ops("GRASP", op.obj)
                    if g:
                        for x in g:
                            self.pending.remove(x)
                        ev["without_grasp"] = True
                    if self.held == op.obj:
                        self.held = None
                self.events.append(ev)
        # 3. fallback after a lost grasp
        if self.held is not None and self._pending_ops("PLACE", self.held):
            j = self.moved.index(self.held)
            self.release_run = self.release_run + 1 if not bool(grasps[j]) else 0
            if self.release_run >= RELEASE_WAIT:
                o = self.held
                pl = self._pending_ops("PLACE", o)[0]
                g = next(op.slot for op in self.plan if op.stage_type == "GRASP" and op.obj == o)
                self.pending.append(g)
                self.pending.sort()
                self.held = None
                self.release_run = 0
                self.events.append({"t": t, "event": "fallback", "slot": pl, "object": o})
        elif self.held is not None:
            self.held = None
        prev = self.cur
        self.cur = self._current()
        if self.cur.slot != prev.slot:
            self.events.append({"t": t, "event": "switch", "from": prev.slot, "to": self.cur.slot,
                                "to_type": self.cur.stage_type})
        return self.cur

    def state(self) -> dict:
        return {"stage_type": self.cur.stage_type, "subtask_text": self.cur.text, "subtask_slot": self.cur.slot,
                "held": self.held, "pending": list(self.pending)}


# ----------------------------------------------------------------------------------------------------------------------
# plans

def _names_to_ops(names: list[str], ti: int, info: dict, texts: dict) -> list[Op]:
    goal = [[x.lower() if i == 0 else x for i, x in enumerate(g)] for g in info["goal"]]
    aux = info["aux"]
    ops = []
    for n in names:
        w = n.split()
        kind = w[0].lower()
        if kind == "grasp":
            st, obj, pk, pi, neg = "GRASP", w[1], None, None, False
        elif kind in ("on", "in"):
            st, obj = "PLACE", w[1]
            pk, pi, neg = "goal", next(i for i, g in enumerate(goal) if g == [kind] + w[1:]), False
        else:
            st = {"open": "OPEN", "close": "CLOSE", "turnon": "TURN_ON", "turnoff": "TURN_OFF"}[kind]
            obj = w[1]
            gi = [i for i, g in enumerate(goal) if g == [kind, obj]]
            if gi:
                pk, pi, neg = "goal", gi[0], False
            else:  # implicit step: tracked predicate open / turnon of the region / switch
                fam = {"open": "open", "close": "open", "turnon": "turnon", "turnoff": "turnon"}[kind]
                pk, pi, neg = "aux", next(i for i, a in enumerate(aux) if a == [fam, obj]), kind in ("close", "turnoff")
        key = (st, obj)
        if key not in texts:
            raise KeyError(f"task {ti}: no subtask text for {key}")
        ops.append(Op(slot=len(ops), stage_type=st, obj=obj, text=texts[key], pred_kind=pk, pred_index=pi, negate=neg))
    return ops


def derive_plans(eps: list[dict], tasks: dict, load_sig) -> dict:
    """tasks: data/signals/tasks.json; load_sig(lerobot_episode) -> npz of psr.signals."""
    from eicl.libero_subtasks import assemble_subtasks, canonical_implicit, demo_events

    plans = {}
    for ti_s, info in tasks.items():
        ti = int(ti_s)
        rows = [r for r in eps if r["task_index"] == ti]
        texts = _texts(ti, info["instruction"])
        if rows[0]["role"] == "held_out":
            g = info["goal"]
            assert len(g) == 1 and g[0][0].lower() in ("on", "in"), g
            names = [f"grasp {g[0][1]}", " ".join([g[0][0].lower()] + g[0][1:])]
            plans[ti] = {"task_index": ti, "role": "held_out", "names": names, "source": "fixed GRASP -> PLACE -> DONE",
                         "ops": [o.to_json() for o in _names_to_ops(names, ti, info, texts)], "share": None}
            continue
        lib = sorted([r for r in rows if r["split"] == "library"], key=lambda r: r["position"])
        demos = {}
        init_true = np.zeros(len(info["goal"]))
        for r in lib:
            s = load_sig(r["lerobot_episode"])
            demos[r["lerobot_episode"]] = demo_events(info["goal"], info["moved"], info["aux"], s["preds"], s["grasps"],
                                                      s["aux"])
            init_true += s["preds"][0]
        implicit = canonical_implicit(demos)
        seqs = {}
        for le, d in demos.items():
            seqs[le] = tuple(st["name"] for st in assemble_subtasks(d["events"], set(implicit)))
        cnt = collections.Counter(seqs.values())
        best = max(cnt.items(), key=lambda kv: (kv[1], -min(le for le, s in seqs.items() if s == kv[0])))[0]
        ops = _names_to_ops(list(best), ti, info, texts)
        plans[ti] = {"task_index": ti, "role": "train", "names": list(best), "source": "most frequent library sequence",
                     "ops": [o.to_json() for o in ops], "share": cnt[best] / len(lib),
                     "sequences": {" | ".join(k): v for k, v in cnt.items()}, "implicit": implicit,
                     "goal_true_at_first_frame": (init_true / len(lib)).tolist(),
                     "pushed_objects": sorted({o.obj for o in ops if o.stage_type == "PLACE"} -
                                              {o.obj for o in ops if o.stage_type == "GRASP"})}
    return plans


def run_episode(plan: list[Op], moved: list[str], actions: np.ndarray, preds, grasps, aux) -> tuple[np.ndarray, list]:
    """Offline labelling: frame f is updated with (command of action f-1, signals of frame f); frame 0 with the settle
    steps' open command. -> slots [T] (len(plan) = DONE) and the event list."""
    m = StageMachine(plan, moved)
    slots = np.zeros(len(actions), np.int16)
    for f in range(len(actions)):
        cmd = -1.0 if f == 0 else float(actions[f - 1][-1])
        slots[f] = m.update(cmd, preds[f], grasps[f], aux[f]).slot
    return slots, m.events


def main() -> None:
    from psr import episodes as E

    eps = E.load()
    tasks = json.load(open(C.PSR_DATA / "signals" / "tasks.json"))

    def load_sig(le):
        return np.load(C.PSR_DATA / "signals" / f"ep_{le:04d}.npz")

    plans = derive_plans(eps, tasks, load_sig)
    out = {"adapter_version": ADAPTER_VERSION, "confirm": CONFIRM, "release_wait": RELEASE_WAIT,
           "plans": {str(k): v for k, v in sorted(plans.items())}}
    blob = json.dumps(out, sort_keys=True).encode()
    out["sha256"] = hashlib.sha256(blob).hexdigest()
    json.dump(out, open(C.PSR_DATA / "plans.json", "w"), indent=1)
    # stage labels of every episode, both sources
    slots_rec, slots_rep, offsets, epi, report = [], [], [0], [], []
    for r in eps:
        ti = r["task_index"]
        plan = ops_from_json(plans[ti]["ops"])
        s = load_sig(r["lerobot_episode"])
        act = np.load(f"{r['dir']}/actions.npy")
        a, ev = run_episode(plan, tasks[str(ti)]["moved"], act, s["preds"], s["grasps"], s["aux"])
        b, ev_b = run_episode(plan, tasks[str(ti)]["moved"], act, s["r_preds"], s["r_grasps"], s["r_aux"])
        slots_rec.append(a)
        slots_rep.append(b)
        offsets.append(offsets[-1] + len(a))
        epi.append(r["lerobot_episode"])
        n = len(plan)
        report.append({"lerobot_episode": r["lerobot_episode"], "task_index": ti, "split": r["split"], "T": len(a),
                       "done_at": int(np.argmax(a == n)) if (a == n).any() else None,
                       "reached_done": bool((a == n).any()), "replay_reached_done": bool((b == n).any()),
                       "agree_frac": float(np.mean(a == b)), "disagree_frames": int(np.sum(a != b)),
                       "fallbacks": sum(e["event"] == "fallback" for e in ev),
                       "out_of_order_grasps": sum(e["event"] == "grasp" and not e["in_order"] for e in ev),
                       "place_without_grasp": sum(bool(e.get("without_grasp")) for e in ev),
                       "events": ev})
    np.savez(C.PSR_DATA / "stages.npz", episodes=np.asarray(epi, np.int64), offsets=np.asarray(offsets, np.int64),
             slots=np.concatenate(slots_rec).astype(np.int16), slots_replay=np.concatenate(slots_rep).astype(np.int16))
    tot = sum(x["T"] for x in report)
    rep = {"adapter_version": ADAPTER_VERSION, "plans_sha256": out["sha256"], "episodes": len(report), "frames": tot,
           "reached_done": sum(x["reached_done"] for x in report),
           "not_reached_done": [(x["lerobot_episode"], x["task_index"], x["split"]) for x in report if not x["reached_done"]],
           "replay_reached_done": sum(x["replay_reached_done"] for x in report),
           "frame_agreement_recorded_vs_replay": float(sum(x["agree_frac"] * x["T"] for x in report) / tot),
           "episodes_with_fallback": sum(x["fallbacks"] > 0 for x in report),
           "episodes_out_of_order": sum(x["out_of_order_grasps"] > 0 for x in report),
           "episodes_place_without_grasp": sum(x["place_without_grasp"] > 0 for x in report),
           "per_episode": report}
    json.dump(rep, open(C.PSR_DATA / "stages_report.json", "w"), indent=1)
    for k, v in sorted(plans.items()):
        print(k, v["role"], v.get("share"), [(o["stage_type"], o["text"]) for o in v["ops"]], v.get("implicit"),
              v.get("pushed_objects"), [round(x, 2) for x in v.get("goal_true_at_first_frame", [])])
    print(json.dumps({k: v for k, v in rep.items() if k != "per_episode"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
