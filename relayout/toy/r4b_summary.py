"""R4b summary: instruction channel and shape cue in the two-dimensional model (toy/runs/{instr,shape}_*.json, and the
fixmix0.4_p1.0 runs as the reference without an instruction or shape). Prints, per run and evaluation step, success on
training / unseen tasks (none / shift / swap) with the instruction and with an empty one.

  python r4b_summary.py [--out runs/r4b_summary.json]
"""
import argparse
import json
import pathlib

RUNS = pathlib.Path(__file__).resolve().parent / "runs"


def parse_args_from_name(name: str) -> dict:
    return {"features": "fixed" if "fixed" in name else "fixmix", "instr": "natural" if "_nat" in name else
            "all" if "_all" in name else "natural" if name.startswith("instr_fixed") else "none",
            "instr_drop": 0.5 if "drop0.5" in name else 0.0, "shape": name.startswith("shape")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    args = p.parse_args()
    rows = []
    logs = RUNS.parent.parent / "logs" / "toy"
    names = sorted({f.stem for f in list(RUNS.glob("instr_*.json")) + list(RUNS.glob("shape_*.json"))}
                   | {f.stem for f in list(logs.glob("instr_*.log")) + list(logs.glob("shape_*.log"))})
    files = [RUNS / f"{n}.json" for n in names] + sorted(RUNS.glob("fixmix0.4_p1.0_s*.json"))
    for f in files:
        if f.exists():
            d = json.loads(f.read_text())
        else:  # still running: the evaluations printed so far (one JSON line per evaluation in the log)
            evs = [json.loads(l) for l in (logs / f"{f.stem}.log").read_text().splitlines() if l.startswith('{"step"')]
            d = {"args": parse_args_from_name(f.stem), "evals": evs}
        a = d["args"]
        for ev in d.get("evals", []):
            r = {"run": f.stem, "step": ev["step"], "features": a["features"], "instr": a.get("instr", "none"),
                 "instr_drop": a.get("instr_drop", 0.0), "shape": a.get("shape", False)}
            for split in ("train_tasks", "held_tasks"):
                for c in ("none", "shift", "swap"):
                    r[f"{split}/{c}"] = round(100 * ev[f"{split}/{c}"]["success"], 1)
                    k = f"{split}/{c}/no_instr"
                    if k in ev:
                        r[k] = round(100 * ev[k]["success"], 1)
            rows.append(r)
    for r in rows:
        w = " ".join(f"{r.get(f'held_tasks/{c}', '-'):>5}" for c in ("none", "shift", "swap"))
        wo = " ".join(f"{r.get(f'held_tasks/{c}/no_instr', '-'):>5}" for c in ("none", "shift", "swap"))
        tr = " ".join(f"{r.get(f'train_tasks/{c}', '-'):>5}" for c in ("none", "shift", "swap"))
        print(f"{r['run']:34s} {r['step']:6d}  train {tr} | unseen, instr {w} | unseen, no instr {wo}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
