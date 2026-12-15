"""E5.1 L2 training angles (latent_e51/GOAL.md section 1.2). The rule was written (and tested) before the curve cells
ran; it is applied once, when the 24 e51_curve cells have results, and its result is not changed afterwards.

  python -m e51_theta     -> outputs/report/e51_theta.json (cells.py reads the e51_l2 angles from it)

Data: B0 without compensation, attempt 1, the 6 L2 tasks (cells.L2_TASKS), init states 0-49:
  E5.0   theta 0, 15, 30, 45, 60, 90: $LL/outputs/eval/e50/l2_tXX/<suite>/task_XX.json (cells.LL_SRC, read only);
  E5.1   theta 20, 25, 35, 40: outputs/eval/e51_curve/l2_tXX/<suite>/task_XX.json (must pass e51_checks.check_cell).
Rule (rule()):
  1. pooled success rate of the 6 tasks at every measured angle (successes / attempts);
  2. a = the first angle where the curve drops to 50%, b = the first angle where it drops to 30%: going through the
     angles in increasing order, linear between neighbouring measured angles (crossing());
  3. training angles {a, (a + b) / 2, b}, each rounded half up to a whole degree (round_half_up; Python's round() would
     round 28.5 to 28); if b - a < 6 (unrounded): {m - 4, m, m + 4} with m = (a + b) / 2 rounded half up;
  4. test angles 15 and 45 (fixed); a training angle less than 5 degrees from a test angle is an error
     (ThetaTooClose: stop and ask, GOAL.md section 7). Then nothing is written to e51_theta.json (the rejected result
     goes to e51_theta_rejected.json), so the e51_l2 cells cannot run.
With E5.0's 6 angles only (pooled 97.3, 78.0, 33.0, 10.0, 0.3, 0%) the rule gives a = 24.33, b = 31.96, {24, 28, 32}.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import pathlib
import sys

import cells as C

LEVEL_A, LEVEL_B = 0.5, 0.3
TEST_THETAS = [15, 45]
MIN_DISTANCE = 5  # a training angle must be at least this far (degrees) from every test angle
NARROW = 6  # b - a below this (degrees): {m - 4, m, m + 4}
E50_THETAS = list(C.L2_THETAS)  # 0, 15, 30, 45, 60, 90
N_INITS = 50
RULE_TEXT = ("pooled success rate of the 6 L2 tasks (B0, no compensation, attempt 1, init states 0-49) at E5.0's 6 and "
             "E5.1's 4 angles; a / b = first angle where the curve (linear between neighbouring measured angles, in "
             "increasing order) drops to 50% / 30%; training angles {a, (a+b)/2, b} rounded half up; if b - a < 6: "
             "{m-4, m, m+4}, m = (a+b)/2 rounded half up; test angles 15 and 45; a training angle less than 5 degrees "
             "from a test angle: stop and ask")


class ThetaTooClose(ValueError):
    """A training angle is less than MIN_DISTANCE degrees from a test angle (GOAL.md section 7: stop and ask)."""


def round_half_up(x: float) -> int:
    return int(math.floor(float(x) + 0.5))


def crossing(points: dict[float, float], level: float) -> float:
    """First angle where the curve through `points` (angle -> rate, linear between neighbouring measured angles in
    increasing order) drops to `level` (rate <= level). A measured point at the level is that angle."""
    xs = sorted(points)
    if points[xs[0]] <= level:
        return float(xs[0])
    for x0, x1 in zip(xs, xs[1:]):
        y0, y1 = points[x0], points[x1]
        if y1 <= level:  # y0 > level here (else the loop would have stopped at x0)
            return x0 + (y0 - level) * (x1 - x0) / (y0 - y1)
    raise ValueError(f"the curve never drops to {level}: {points}")


def rule(points: dict[float, float]) -> dict:
    """GOAL.md section 1.2 on a curve angle -> pooled rate. Raises ThetaTooClose if a training angle is too close to
    a test angle (the result is attached to the exception as .result)."""
    a, b = crossing(points, LEVEL_A), crossing(points, LEVEL_B)
    if b - a < NARROW:
        m = round_half_up((a + b) / 2)
        train, branch = [m - 4, m, m + 4], f"b - a < {NARROW}: m - 4, m, m + 4"
    else:
        train, branch = [round_half_up(a), round_half_up((a + b) / 2), round_half_up(b)], "a, (a + b) / 2, b"
    train = sorted(set(train))
    close = [{"train": t, "test": s, "distance": abs(t - s)} for t in train for s in TEST_THETAS
             if abs(t - s) < MIN_DISTANCE]
    out = {"a_deg": a, "b_deg": b, "b_minus_a": b - a, "mid_deg": (a + b) / 2, "branch": branch,
           "train_thetas": train, "test_thetas": list(TEST_THETAS), "too_close": close}
    if close:
        err = ThetaTooClose(f"training angles {train} are less than {MIN_DISTANCE} degrees from a test angle: {close}")
        err.result = out
        raise err
    return out


# ----------------------------------------------------------------------------------------------------------------------
# data

def e50_path(theta: int, suite: str, tid: int) -> pathlib.Path:
    return C.LL_SRC / f"outputs/eval/e50/l2_t{theta:02d}/{suite}/task_{tid:02d}.json"


def curve_path(theta: int, suite: str, tid: int) -> pathlib.Path:
    return C.result_path(f"e51_curve/l2_t{theta:02d}/{suite}/{tid}")


def cell_count(path: pathlib.Path, theta: int) -> dict:
    """Successes of attempt 1 on init states 0-49 of one L2 cell (B0, no compensation)."""
    d = json.loads(path.read_text())
    inits = [tr["init_state"] for tr in d["trials"]]
    if inits != list(range(N_INITS)) or d["multi_attempt"]["theta"] != float(theta) or d["multi_attempt"]["compensate"]:
        raise ValueError(f"{path}: not B0 at theta {theta} on init states 0-49")
    k = sum(tr["attempts"][0]["success"] for tr in d["trials"])
    return {"successes": k, "n": len(inits), "version": d["libero_latent_version"], "host": d.get("host")}


def counts(require_checks: bool = True) -> dict:
    """theta -> task name -> {successes, n, source, result file}. The E5.1 curve cells must pass e51_checks.check_cell
    first (protocol, version, scenes); E5.0's cells passed latent_checks in the E5.0 report."""
    out: dict[int, dict] = {}
    for th in sorted(E50_THETAS + C.E51_CURVE_THETAS):
        out[th] = {}
        for suite, tid, name in C.L2_TASKS:
            if th in C.E51_CURVE_THETAS:
                cell = f"e51_curve/l2_t{th:02d}/{suite}/{tid}"
                if require_checks:
                    import e51_checks

                    chk = e51_checks.check_cell(cell)
                    if not chk["ok"]:
                        raise ValueError(f"{cell} does not pass e51_checks: {chk['problems'][:5]}")
                p, src, rel = curve_path(th, suite, tid), "e51_curve", str(curve_path(th, suite, tid).relative_to(C.LL))
            else:
                p, src = e50_path(th, suite, tid), "e50"
                rel = "$LL/" + str(p.relative_to(C.LL_SRC))
            out[th][name] = {**cell_count(p, th), "source": src, "result": rel}
    return out


def pooled(cnt: dict) -> dict[int, dict]:
    res = {}
    for th, tasks in cnt.items():
        k, n = sum(v["successes"] for v in tasks.values()), sum(v["n"] for v in tasks.values())
        res[th] = {"successes": k, "n": n, "rate": k / n}
    return res


def code_version() -> dict:
    import multi_attempt as M

    src = pathlib.Path(__file__).read_bytes()
    return {"libero_latent_version": M.VERSION, "e51_theta_sha1": hashlib.sha1(src).hexdigest()}


def main(argv: list[str]) -> None:
    import retry_stats as R

    with contextlib.redirect_stdout(sys.stderr):
        cnt = counts()
        pool = pooled(cnt)
        points = {th: v["rate"] for th, v in pool.items()}
        e50_only = rule({th: v["rate"] for th, v in pool.items() if th in E50_THETAS})
        out = {"rule": RULE_TEXT, "code": code_version(), "task_names": [name for _, _, name in C.L2_TASKS],
               "per_angle_task": {str(th): v for th, v in cnt.items()},
               "pooled": {str(th): {**v, "wilson95": R.wilson(v["successes"], v["n"])} for th, v in pool.items()},
               "e50_only": {k: e50_only[k] for k in ("a_deg", "b_deg", "train_thetas")}}
        try:
            res = rule(points)
        except ThetaTooClose as e:
            out.update(e.result, ok=False, stop=str(e))
            C.THETA_FILE.with_name("e51_theta_rejected.json").write_text(json.dumps(out, indent=1))
            raise SystemExit(f"STOP (GOAL.md section 7): {e}")
        out.update(res, ok=True)
        C.THETA_FILE.parent.mkdir(parents=True, exist_ok=True)
        C.THETA_FILE.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("a_deg", "b_deg", "branch", "train_thetas", "test_thetas", "e50_only")}
                     | {"pooled": {th: round(v["rate"], 4) for th, v in pool.items()}}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
