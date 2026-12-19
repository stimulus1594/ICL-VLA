"""Generate matched data, extract cross-scene evidence and train only the new adapter."""

from __future__ import annotations

import heads
import numpy as np
import teachers
from protocol import OUT, array_hash, atomic, file_hash, progress, read, require


def folder(i):
    return OUT / "examples" / f"pair{i:03d}"


def generate(rank, emit):
    for i, c in enumerate(teachers.cases()):
        if i % 8 != rank:
            continue
        path = folder(i)
        path.mkdir(exist_ok=True, parents=True)
        record = path / "verified.json"
        if not record.exists():
            data = teachers.make(c)
            if data is not None:
                heads.save(path / "data.npz", data)
            atomic(record, {"case": c, "eligible": data is not None})
        row = read(record)
        require(row["case"] == c, "stale case")
        emit(1, int(row["eligible"]), 0)


def manifest():
    accepted = {}
    for i, c in enumerate(teachers.cases()):
        meta = read(folder(i) / "verified.json")
        require(meta["case"] == c, "collection mismatch")
        if meta["eligible"]:
            accepted[i] = c
    pairs = {}
    for i, c in accepted.items():
        partners = [
            k
            for k, v in accepted.items()
            if v["task"] != c["task"] and v["split"] == c["split"] and v["init"] != c["init"]
        ]
        require(partners, "no cross-scene support")
        pairs[i] = partners[(i * 13 + 17) % len(partners)]
    train = {i for i in accepted if accepted[i]["split"] == "fit"}
    val = set(accepted) - train
    require(
        len(train) >= 16 and len(val) >= 4 and all((i in val) == (k in val) for i, k in pairs.items()),
        "bad teacher split",
    )
    return pairs


def extract(rank, actor, emit):
    from ground_agent import features

    for i, partner in manifest().items():
        if i % 8 != rank:
            continue
        path = folder(i)
        cache = path / "features.npz"
        if not cache.exists():
            with (
                np.load(path / "data.npz", allow_pickle=False) as a,
                np.load(folder(partner) / "data.npz", allow_pickle=False) as b,
            ):
                target = {k: a[k] for k in a.files if k != "video"}
                support = {k: b[k] for k in ("video", "start")}
            data = features(actor, target, support, 10991 + i)
            require(all(np.isfinite(v).all() for v in data.values()), "nonfinite cache")
            heads.save(cache, data)
        emit(1, 1, 4 * 25)
    require(actor.inputs_checked == actor.calls, "frozen input boundary")


def save_weights(path, params, norms):
    packed = {"param_" + k: np.asarray(v, np.float32) for k, v in params.items()}
    packed.update({"norm_" + k: np.asarray(v, np.float32) for k, v in norms.items()})
    require(all(np.isfinite(v).all() for v in packed.values()), "nonfinite weights")
    heads.save(path, packed)
    return file_hash(path)


def load_weights(path, sha):
    require(not path.is_symlink() and file_hash(path) == sha, "adapter mismatch")
    with np.load(path, allow_pickle=False) as f:
        p = {k[6:]: f[k] for k in f.files if k.startswith("param_")}
        n = {k[5:]: f[k] for k in f.files if k.startswith("norm_")}
        require(len(p) + len(n) == len(f.files) and "mixing" in p and "calibration" in n, "unexpected tree")
    require(
        all(v.dtype == np.float32 and np.isfinite(v).all() for v in [*p.values(), *n.values()]),
        "corrupt parameters",
    )
    return p, n


def fit():
    import ground_model as gm

    schedule = list(teachers.cases())
    pairs = manifest()
    cache = []
    for i in pairs:
        with np.load(folder(i) / "features.npz", allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        data["validation"] = np.full(2, schedule[i]["split"] == "val", bool)
        cache.append(data)
    arrays = {k: np.concatenate([data[k] for data in cache]) for k in cache[0]}

    def emit(step, stats):
        progress(
            phase=3,
            steps=step,
            training=1,
            evaluating=0,
            planned=gm.OPT_STEPS,
            val_id=stats["id_acc"],
            val_closer=stats["target_closer"],
            val_cm=stats["distance_cm"],
            val_action_mae=stats["action_mae"],
        )

    params, norms, report = gm.train(arrays, emit)
    path = OUT / "grounding.npz"
    sha = save_weights(path, params, norms)
    p, n = load_weights(path, sha)
    require(
        all(np.array_equal(a[k], v) for a, b in ((p, params), (n, norms)) for k, v in b.items()),
        "reload error",
    )
    report.update(
        adapter_sha=sha,
        candidates=len(schedule),
        verified_groups=len(pairs),
        excluded=[i for i in range(len(schedule)) if i not in pairs],
        cross_scene_pairs=[[i, k] for i, k in pairs.items()],
        teacher_trajectories=len(pairs) * 4,
        cache_digest=array_hash(*[arrays[k] for k in sorted(arrays)]),
        base_mix=(1 / (1 + np.exp(-p["mixing"]))).tolist(),
    )
    atomic(OUT / "fitted.json", report)
