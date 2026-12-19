import audit_time as clock
import numpy as np
import pytest
from protocol import array_hash


def fixture():
    states = np.zeros((126, 8), "f")
    states[:, 2] = 0.15
    states[82:106, 2] = 0.06
    states[:, 6:] = 0.02
    commands = np.zeros((125, 7), "f")
    physical = np.asarray([("empty", False)] * 91 + [("milk", False)] * 14 + [("milk", True)] * 20)
    stops = {}
    for name, t in [("phase", 105), ("one", 106), ("next", 110), ("free", 125)]:
        stops[name] = {
            "t": t,
            "prefix": array_hash(commands[:t], states[: t + 1]),
            "grasp": 92,
            "first": "milk",
            "lift": 106 if t >= 106 else None,
            "held_high": t >= 106,
            "status": "DONE" if t < 125 else "TIMEOUT",
            "guarded": "REJECT",
        }
    return {"stops": stops}, states, commands, physical


def test_absorbing_time_controls():
    x, s, u, p = fixture()
    q = clock.compare(x, "milk", s, u, p)
    assert not clock.success(q["phase"]) and clock.success(q["one"])
    assert clock.success(q["fixed_110"]) and not clock.success(q["fixed_110"], 3)
    assert not clock.success(q["one_guard"]) and q["motion"]["t"] == 110
    assert not clock.success(clock.compare(x, "soup", s, u, p)["wait_1"])
    assert clock.select(s[:106], 105)["wait_1"] is None
    assert clock.select(s, None)["wait_1"] is None
    s[98, 2] += 0.01
    with pytest.raises(ValueError):
        clock.compare(x, "milk", s, u, p)


def test_empty_or_dropped():
    x, s, _u, p = fixture()
    p[109] = ["empty", False]
    assert not clock.success(clock.score(110, "milk", x["stops"]["free"], p))
    assert not clock.success(clock.score(120, "milk", x["stops"]["free"], p))
    assert not clock.success(clock.score(110, "wrong", x["stops"]["free"], p))
    assert clock.score(90, "milk", x["stops"]["free"], p)["first"] is None
    assert clock.select(s, None)["fixed_110"] == 110
    assert clock.select(s[:109], None)["motion"] is None


def test_structure():
    x, s, u, p = fixture()
    points = clock.compare(x, "milk", s, u, p)
    row = {"case": {"source": "robot", "shift": False}, "request": "AB1", "goal": "milk", "observed": points}
    z = clock.summarize([row])["robot_regular_dual"]
    assert z["phase"]["false_done"] == z["one"]["vs_phase"]["gain"] == 1
    assert z["fixed_110"]["complete"] == 1 and not z["fixed_110"]["false_done"]
    assert z["one_guard"]["done"] == 0


def test_reject_tampered_timing():
    import verify_release

    x, s, u, p = fixture()
    row = {"goal": "milk", "observed": clock.compare(x, "milk", s, u, p)}
    verify_release.confirm_clock(row, x)
    row["observed"]["fixed_110"]["t"] = 111
    row["observed"]["fixed_110"]["lag"] = 5
    with pytest.raises(ValueError, match="control decision time"):
        verify_release.confirm_clock(row, x)
    row["observed"] = clock.compare(x, "milk", s, u, p)
    row["observed"]["phase"]["t"] = 104
    with pytest.raises(ValueError, match="original decision time"):
        verify_release.confirm_clock(row, x)
