"""Seconds per training step from the tqdm progress lines of a training log (contextflow.train):
"Progress on: <n>it/<N>it ... elapsed:HH:MM:SS" -> (elapsed(b) - elapsed(a)) / (b - a) over a window of steps, and the
logged losses ("Step <n>: grad_norm=..., loss=...").

  python scripts/step_time.py logs/train_ci_l_smoke.log [--from 50] [--to 290] [--json]
"""

import argparse
import json
import re

PROG = re.compile(r"Progress on: ([0-9.]+)(k?)it/([0-9.]+)(k?)it .*elapsed:([0-9:]+)")
STEP = re.compile(r"Step (\d+): grad_norm=([0-9.na]+), loss=([0-9.na]+)")


def secs(s: str) -> int:
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def parse(path: str):
    prog, steps = [], []
    for line in open(path, errors="replace"):
        for m in PROG.finditer(line):
            n = float(m.group(1)) * (1000 if m.group(2) else 1)
            prog.append((int(round(n)), secs(m.group(5))))
        for m in STEP.finditer(line):
            steps.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return prog, steps


def window(prog, a: int, b: int):
    pa = [p for p in prog if p[0] >= a]
    pb = [p for p in prog if p[0] <= b]
    if not pa or not pb or pb[-1][0] <= pa[0][0]:
        return None
    (n0, t0), (n1, t1) = pa[0], pb[-1]
    return (t1 - t0) / (n1 - n0), n0, n1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--from", dest="a", type=int, default=50)
    p.add_argument("--to", dest="b", type=int, default=10 ** 9)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    prog, steps = parse(args.log)
    w = window(prog, args.a, args.b)
    res = {"log": args.log, "s_per_step": None if w is None else round(w[0], 3),
           "window": None if w is None else [w[1], w[2]], "last_progress": prog[-1] if prog else None,
           "losses": [[s, l] for s, _, l in steps]}
    if args.json:
        print(json.dumps(res))
    else:
        print(f"{args.log}: {res['s_per_step']} s/step over steps {res['window']}, last {res['last_progress']}, "
              f"loss {steps[0][2] if steps else None} -> {steps[-1][2] if steps else None} ({len(steps)} logged)")


if __name__ == "__main__":
    main()
