"""Phase captions of the 36 training tasks (cappro GOAL.md 5.2).

Phases are the task's subtasks from the embodied_icl labels (canonical sequence = the most common subtask sequence of
the task's 50 raw demos). The three single-subtask tasks (LIBERO-Goal: open the middle drawer, push the plate, turn on
the stove) are split at the first gripper contact (contextflow.cappro_contact) into "approach" and "complete".

Each subtask gets one English sentence in the style of the paper's Fig. 3 ("Approach and grasp the fan", "Move and
rotate the fan", "Place the fan"), from these templates:
  grasp X        "Reach for and grasp the <X> with the <hand> hand"
  on X Y         "Move the <X> and place it on the <Y>"
  in X Y         "Move the <X> and put it in the <Y>"        (X into a drawer: "... put it inside the <Y>")
  open / close / turnon R and the approach / complete phases: one sentence per task (CAPTION_OVERRIDES)
Object names come from the task instruction and the BDDL file (OBJECT_NAMES; e.g. moka_pot_1 / moka_pot_2 start in the
BDDL regions moka_pot_right_init_region / moka_pot_left_init_region). The hand is the acting_hand attribute of the
task's LIBERO-Ego hdf5 files (read in contextflow.cappro_bank; the 50 videos of a task all use the same hand), so all
50 videos of a task share the captions. The hand is named in the phases where the hand starts on a new object.

  source $CP/env.sh; cd $CP/code
  python -m contextflow.cappro_captions write      # $CP/data/captions/<suite>_task<NN>.json, 36 files
  python -m contextflow.cappro_captions write --held_out   # data/captions_heldout/: the 4 held-out tasks, same rules,
                                                           # only for the offline caption loss of T2 (never trained on)
"""

from __future__ import annotations

import collections
import json
import os
import pathlib

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
CAPTION_DIR = pathlib.Path(CP_ROOT) / "data" / "captions"
SINGLE_SUBTASK_SPLIT = ("approach", "complete")

# object / region id -> name, per task (cf_task_id); taken from the instruction, the BDDL where the instruction is silent
OBJECT_NAMES: dict[int, dict[str, str]] = {
    100: {"porcelain_mug_1": "white mug", "plate_1": "left plate", "white_yellow_mug_1": "yellow and white mug",
          "plate_2": "right plate"},
    101: {"porcelain_mug_1": "white mug", "plate_1": "plate", "chocolate_pudding_1": "chocolate pudding"},
    102: {"white_yellow_mug_1": "yellow and white mug", "microwave_1_heating_region": "microwave"},
    103: {"moka_pot_1": "moka pot", "flat_stove_1_cook_region": "stove"},
    104: {"alphabet_soup_1": "alphabet soup", "cream_cheese_1": "cream cheese box", "basket_1_contain_region": "basket"},
    105: {"alphabet_soup_1": "alphabet soup", "tomato_sauce_1": "tomato sauce", "basket_1_contain_region": "basket"},
    106: {"moka_pot_2": "left moka pot", "moka_pot_1": "right moka pot", "flat_stove_1_cook_region": "stove"},
    107: {"cream_cheese_1": "cream cheese box", "butter_1": "butter", "basket_1_contain_region": "basket"},
    108: {"akita_black_bowl_1": "black bowl", "white_cabinet_1_bottom_region": "bottom drawer of the cabinet"},
    109: {"black_book_1": "book", "desk_caddy_1_back_contain_region": "back compartment of the caddy"},
    110: {"akita_black_bowl_1": "bowl", "plate_1": "plate"},
    111: {"wine_bottle_1": "wine bottle", "wine_rack_1_top_region": "rack"},
    112: {"akita_black_bowl_1": "bowl", "wooden_cabinet_1_top_region": "top drawer"},
    113: {"cream_cheese_1": "cream cheese", "akita_black_bowl_1": "bowl"},
    114: {"wine_bottle_1": "wine bottle", "wooden_cabinet_1_top_side": "top of the cabinet"},
    117: {"akita_black_bowl_1": "bowl", "flat_stove_1_cook_region": "stove"},
    118: {"akita_black_bowl_1": "bowl", "wooden_cabinet_1_top_side": "top of the cabinet"},
    **{t: {f"{o}_1": n, "basket_1_contain_region": "basket"} for t, o, n in (
        (120, "orange_juice", "orange juice"), (121, "ketchup", "ketchup"), (122, "cream_cheese", "cream cheese"),
        (123, "bbq_sauce", "bbq sauce"), (124, "alphabet_soup", "alphabet soup"), (126, "salad_dressing", "salad dressing"),
        (127, "butter", "butter"), (129, "chocolate_pudding", "chocolate pudding"))},
    **{t: {"akita_black_bowl_1": "black bowl", "plate_1": "plate"} for t in (130, 131, 132, 133, 134, 137, 138, 139)},
    # held-out tasks: only for the offline caption loss of T2 (data/captions_heldout); never used in training
    **{t: {"akita_black_bowl_1": "black bowl", "plate_1": "plate"} for t in (135, 136)},
    125: {"milk_1": "milk", "basket_1_contain_region": "basket"},
    128: {"tomato_sauce_1": "tomato sauce", "basket_1_contain_region": "basket"},
}
HELDOUT_CAPTION_DIR = pathlib.Path(CP_ROOT) / "data" / "captions_heldout"

# subtasks whose sentence is not a template (articulation, switches, the approach / complete split)
CAPTION_OVERRIDES: dict[int, dict[str, str]] = {
    101: {"on chocolate_pudding_1 living_room_table_plate_right_region":
          "Move the chocolate pudding and place it to the right of the plate"},
    102: {"in white_yellow_mug_1 microwave_1_heating_region": "Move the yellow and white mug and put it in the microwave",
          "close microwave_1": "Close the microwave door with the {hand} hand"},
    103: {"turnon flat_stove_1": "Reach for the stove knob with the {hand} hand and turn on the stove"},
    108: {"in akita_black_bowl_1 white_cabinet_1_bottom_region": "Move the black bowl and put it inside the bottom drawer of the cabinet",
          "close white_cabinet_1_bottom_region": "Push the bottom drawer of the cabinet closed with the {hand} hand"},
    112: {"open wooden_cabinet_1_top_region": "Reach for the top drawer with the {hand} hand and pull it open",
          "in akita_black_bowl_1 wooden_cabinet_1_top_region": "Move the bowl and put it inside the top drawer"},
    113: {"on cream_cheese_1 akita_black_bowl_1": "Move the cream cheese and put it in the bowl"},
    114: {"on wine_bottle_1 wooden_cabinet_1_top_side": "Move the wine bottle and place it on top of the cabinet"},
    118: {"on akita_black_bowl_1 wooden_cabinet_1_top_side": "Move the bowl and place it on top of the cabinet"},
    115: {"approach": "Reach toward the plate with the {hand} hand",
          "complete": "Push the plate to the front of the stove"},
    116: {"approach": "Reach for the stove knob with the {hand} hand",
          "complete": "Turn the knob to switch on the stove"},
    119: {"approach": "Reach for the handle of the middle drawer with the {hand} hand",
          "complete": "Pull the middle drawer of the cabinet open"},
}


def caption_for(task_id: int, subtask: str, hand: str) -> str:
    over = CAPTION_OVERRIDES.get(task_id, {})
    if subtask in over:
        return over[subtask].format(hand=hand)
    names = OBJECT_NAMES[task_id]
    parts = subtask.split()
    if parts[0] == "grasp":
        return f"Reach for and grasp the {names[parts[1]]} with the {hand} hand"
    if parts[0] == "on":
        return f"Move the {names[parts[1]]} and place it on the {names[parts[2]]}"
    if parts[0] == "in":
        return f"Move the {names[parts[1]]} and put it in the {names[parts[2]]}"
    raise KeyError(f"no caption rule for task {task_id} subtask {subtask!r}")


def training_tasks(held_out: bool = False) -> list[dict]:
    """The 36 training tasks (held_out=True: the 4 held-out tasks) with suite, ids, instruction, LIBERO-Ego task name
    and acting hand."""
    from contextflow import cappro_bank

    splits = json.load(open(f"{CF_ROOT}/data/splits.json"))
    suite_map = {o["cf_task_id"]: o for o in json.load(open(f"{CF_ROOT}/data/libero4/suite_map.json"))}
    rows = []
    idx = [v["task_index"] for v in splits["held_out"].values()] if held_out else splits["text_train_task_indices"]
    for i in idx:
        o = suite_map[100 + i]
        name = cappro_bank.task_name(o["suite"], o["suite_task_id"])
        hands = {json.loads(p.read_text())["acting_hand"]
                 for p in (pathlib.Path(cappro_bank.BANK_ROOT) / "human" / name / "libero").glob("demo_*/ego/meta.json")}
        assert len(hands) == 1, (name, hands)
        rows.append({"cf_task_id": o["cf_task_id"], "task_index": o["task_index"], "suite": o["suite"],
                     "suite_task_id": o["suite_task_id"], "instruction": o["instruction"], "ego_task": name,
                     "hand": hands.pop()})
    assert len(rows) == (4 if held_out else 36)
    return rows


def canonical_sequences(held_out: bool = False) -> dict[int, list[str]]:
    """cf_task_id -> the most common subtask sequence among the raw demos of the task's label file (all 50 raw demos,
    not only the ones in libero4); the label file is the one of the task's first libero4 episode."""
    from contextflow import cappro_labels as L
    from libero_icl.episodes import list_episodes

    out = {}
    for t in training_tasks(held_out):
        ep = list_episodes(f"{CF_ROOT}/data/libero4", [t["cf_task_id"]])[0]
        rec = L.manifest()[L.lerobot_episode_index(json.loads((ep.path / "meta.json").read_text())["src"])]
        lab = L.label_file(rec["suite"], L.label_task_name(rec["hdf5_file"]))
        seqs = collections.Counter(tuple(s["name"] for s in d["subtasks"]) for d in lab["demos"].values() if d["subtasks"])
        out[t["cf_task_id"]] = list(seqs.most_common(1)[0][0])
    return out


def write(held_out: bool = False) -> None:
    from openpi.models import tokenizer as _tokenizer

    tok = _tokenizer.PaligemmaTokenizer(96)
    seqs = canonical_sequences(held_out)
    out_dir = HELDOUT_CAPTION_DIR if held_out else CAPTION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in training_tasks(held_out):
        tid = t["cf_task_id"]
        names = seqs[tid]
        split = len(names) == 1
        phase_names = list(SINGLE_SUBTASK_SPLIT) if split else names
        # every subtask name any demo of the task can have gets a caption (demos are captioned by subtask name)
        phases = []
        for k, n in enumerate(phase_names):
            cap = caption_for(tid, n, t["hand"])
            inp, mask, tgt, loss_mask, hand_mask = tok.tokenize_caption_teacher_forcing(cap)  # raises if > 96 tokens
            phases.append({"k": k, "subtask": n, "caption": cap, "num_tokens": int(mask.sum()),
                           "hand_side_tokens": int(hand_mask.sum())})
        out = {**t, "label_subtasks": names, "split_single_subtask": split,
               "split_rule": "approach = [0, first gripper contact with the goal object), complete = the rest "
                             "(contextflow.cappro_contact)" if split else None,
               "phases": phases, "K_T": len(phases)}
        (out_dir / f"{t['ego_task']}.json").write_text(json.dumps(out, indent=1))
        lines.append(out)
        print(f"{tid} {t['ego_task']:24s} {t['hand']:5s} K={len(phases)} " +
              " | ".join(f"{p['caption']} ({p['num_tokens']})" for p in phases))
    print(f"{len(lines)} caption files in {out_dir}; max tokens "
          f"{max(p['num_tokens'] for o in lines for p in o['phases'])}")


if __name__ == "__main__":
    import sys

    assert sys.argv[1:] in (["write"], ["write", "--held_out"]), "usage: python -m contextflow.cappro_captions write [--held_out]"
    write(held_out="--held_out" in sys.argv)
