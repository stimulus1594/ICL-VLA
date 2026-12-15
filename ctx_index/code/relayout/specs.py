"""Which objects a layout mode may move, per training task (converted-data task id = 100 + LeRobot task_index).

target: the object the task picks up (first argument of the goal predicate); place: the object it goes on / into.
group: objects moved together with the target by a "shift" mode, so that the instruction stays true (the bowl and the
object its description refers to); None = the target sits on / in a fixture (cabinet, stove, drawer) and is not moved.
place_movable: a "place" mode may move the place object alone (False when the instruction refers to it, e.g. "between
the plate and the ramekin"). swap: a "swap" mode exchanges the target with another movable object (Object suite only;
the two Spatial bowls look identical, so a swap would not change the image).
"""

from __future__ import annotations

RAMEKIN = "glazed_rim_porcelain_ramekin_1"
BOWL = "akita_black_bowl_1"


def _spatial(suite_task_id: int, group, place_movable: bool) -> dict:
    return {"suite": "libero_spatial", "suite_task_id": suite_task_id, "target": BOWL, "place": "plate_1",
            "group": group, "place_movable": place_movable, "swap": False}


def _object(suite_task_id: int, target: str) -> dict:
    return {"suite": "libero_object", "suite_task_id": suite_task_id, "target": target, "place": "basket_1",
            "group": [target], "place_movable": True, "swap": True}


TRAIN_SPECS = {
    # LIBERO-Object training tasks
    120: _object(9, "orange_juice_1"),
    121: _object(4, "ketchup_1"),
    122: _object(1, "cream_cheese_1"),
    123: _object(3, "bbq_sauce_1"),
    124: _object(0, "alphabet_soup_1"),
    126: _object(2, "salad_dressing_1"),
    127: _object(6, "butter_1"),
    129: _object(8, "chocolate_pudding_1"),
    # LIBERO-Spatial training tasks
    130: _spatial(6, [BOWL, "cookies_1"], True),  # next to the cookie box
    131: _spatial(4, None, True),  # in the top drawer of the wooden cabinet
    132: _spatial(5, [BOWL, RAMEKIN], True),  # on the ramekin
    133: _spatial(7, None, True),  # on the stove
    134: _spatial(0, [BOWL, "plate_1", RAMEKIN], False),  # between the plate and the ramekin
    137: _spatial(1, [BOWL, RAMEKIN], True),  # next to the ramekin
    138: _spatial(2, None, True),  # from table center
    139: _spatial(9, None, True),  # on the wooden cabinet
}

# held-out tasks (never used for data generation; listed for the evaluation scripts)
HELD_OUT = {125: ("libero_object", 7), 128: ("libero_object", 5), 135: ("libero_spatial", 3), 136: ("libero_spatial", 8)}
