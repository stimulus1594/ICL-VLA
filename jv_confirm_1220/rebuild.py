"""Read-only recovery of completed, versioned work from the interrupted development run."""

from __future__ import annotations

import shutil

import camera_bank as bank
import clock_trials as trials
import numpy as np
import pick
import verify_rgb as rgb
from protocol import OUT, ROOT, atomic, file_hash, read, require

ORIGINAL = "b103ac14ca57aa3e8cd11d92d4d6134bd50a0c21"


def safe_file(root, p):
    return p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())


def prior(root, role, ident):
    if root is None or not safe_file(root, root / "failed.json"):
        return None
    old = read(root / "identity.json")
    require(old == dict(ident, prefix="jvdc20", role=role, code=ORIGINAL), "unmatched source")
    # Only replay records from the original controls, with matching upstream identities.
    for k in ("confirm_agent", "confirm_control"):
        rel = "jv_confirm_1220/" + k + ".py"
        require(file_hash(ROOT / rel) == file_hash(root.parent / rel), "source action drift")
    return root


def copy_files(root, paths):
    for src in paths:
        require(safe_file(root, src), "invalid resume path")
    for src in paths:
        dst = OUT / src.relative_to(root)
        require(not dst.exists(), "resume overwrite")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        require(file_hash(dst) == file_hash(src), "resume changed")


def restore(root, role):
    if root is None:
        return 0
    files = []
    saved = 0
    if role == "guard":
        for domain, seq in [("wrist", bank.physical_cases()), ("demo", bank.supports())]:
            for i, ex in enumerate(seq):
                p = root / f"slot{i % bank.WORKERS}" / f"{domain}-{i:04}.json"
                if not safe_file(root, p):
                    continue
                d = read(p)
                require(d["idx"] == i and d["domain"] == domain, "resumed feature")
                if d["n"]:
                    a = p.with_suffix(".npz")
                    if not safe_file(root, a):
                        continue
                    with np.load(a, allow_pickle=False) as z:
                        if (
                            z["x"].shape != (d["n"], 3456)
                            or z["y"].shape != (d["n"],)
                            or not np.isfinite(z["x"]).all()
                        ):
                            continue
                    files.append(a)
                files.append(p)
                saved += 1
    else:
        for i, c in enumerate(trials.cases(role)):
            f = root / f"slot{i % 8}" / f"cell{i // 8:03}"
            if not safe_file(root, f / "case.json"):
                continue
            meta = read(f / "case.json")
            require(meta["case"] == c, "case order")
            if not meta["fixture"]["eligible"]:
                continue
            files.append(f / "case.json")
            for pos in pick.POSITIONS:
                start = f / pos / "initial.npz"
                if not safe_file(root, start):
                    continue
                files.append(start)
                for code in trials.CODES:
                    for v in trials.arms(role):
                        path = trials.paths(f, pos, v, code)
                        if not safe_file(root, path):
                            continue
                        x = read(path)
                        require(
                            x["scene"] == meta["fixture"][pos]["state"]
                            and all("online_status" not in b for b in x["stops"].values()),
                            "previous policy",
                        )
                        items = [path, path.with_suffix(".npz")]
                        if any(b["status"] == "DONE" for b in x["stops"].values()):
                            items.append(path.with_suffix(".features.npz"))
                        if all(safe_file(root, p) for p in items):
                            files.extend(items)
                            saved += 1
    copy_files(root, files)
    return saved


def inventory(data):
    counts = {}
    for split, d in zip(("train", "val"), data, strict=True):
        counts[split] = {}
        for name, n in [("demo", rgb.N), ("wrist", rgb.N + 1)]:
            x, y = d[name]
            require(
                x.shape == (len(y), 3456) and y.ndim == 1 and np.isfinite(x).all(), "invalid features " + name
            )
            require(set(y) <= set(range(n)), "unexpected label")
            counts[split][name] = np.bincount(y, minlength=n).tolist()
    return counts


def supplement(data, model, emit):
    """Only training layouts. Complementary placements and grasp heights for sparse classes."""
    before = inventory(data)
    changed = 0
    for split, d in zip(("train", "val"), data, strict=True):
        ids = range(24) if split == "train" else range(24, 30)
        floor = 8 if split == "train" else 2
        x, y = d["wrist"]
        have = np.bincount(y, minlength=rgb.N + 1)
        require(min(before[split]["demo"]) > 0, "missing video support")
        possible = {}
        for attempt, (dz, rot) in enumerate(
            ((0.01, 0.0), (0.03, 0.0), (-0.005, 0.0), (0.00, 0.35), (0.02, -0.35))
        ):
            if have.min() >= floor:
                break
            for k in bank.source.LAYOUTS:
                if have.min() >= floor:
                    break
                for j in range(6):
                    if have.min() >= floor:
                        break
                    for i in ids:
                        if (k, j) in possible and have[possible[k, j]] >= floor and have[rgb.EMPTY] >= floor:
                            break
                        if attempt == 0 and (j - i) % 2 == 0:
                            continue
                        frames, ys, _, target = bank.capture(
                            i, k, j, offset=dz, turn=rot, trial=attempt + 1, details=True
                        )
                        possible[k, j] = target
                        changed += 1
                        if ys:
                            z = rgb.wrist(model.vision(np.stack(frames)))
                            x = np.concatenate([x, z])
                            y = np.concatenate([y, np.asarray(ys, dtype=np.int32)])
                            have += np.bincount(ys, minlength=rgb.N + 1)
                        emit(changed, split, have)
        d["wrist"] = (x, y)
    return {"before": before, "after": inventory(data), "supplemental": changed}


def write_partial(role, target):
    """Publish validated physical endpoints separately if calibration is unavailable."""
    from open_run import compact

    for rank in range(8):
        part = []
        for i, c in enumerate(trials.cases(role)[rank::8]):
            f = OUT / f"slot{rank}" / f"cell{i:03d}"
            m = read(f / "case.json")
            require(m["case"] == c, "raw order")
            rows = {}
            if m["fixture"]["eligible"]:
                for arm in trials.arms(role):
                    rows[arm] = {
                        f"{p}_learned_{code}": read(trials.paths(f, p, arm, code))
                        for p in pick.POSITIONS
                        for code in trials.CODES
                    }
            part.append(dict(m, rows=rows))
        compact(target / f"raw{rank}.json", part)
    atomic(target / "physical.json", {"role": role, "verified_after": False, "guard_evaluated": False})
