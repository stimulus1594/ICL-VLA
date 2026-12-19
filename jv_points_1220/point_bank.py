"""No evaluation keys in fitting. Ranker training uses only videos and scene images from different episodes."""

from __future__ import annotations

import numpy as np
import open_samples as src
import point_scenes as scenes
from protocol import OUT, array_hash, atomic, file_hash, read, require

WORKERS = 8


def videos():
    tasks = []
    for (i, source, split), keys in sorted(src.bank().items()):
        require(i in src.TRAIN_IDS, "target split")
        for k in keys[: 20 if split == "train" else 4]:
            tasks.append((i, src.SOURCES.index(source), split == "val", k))
    return tasks


def collect(actor, rank, folder, emit):
    import correspond
    from batches import clip

    for i in range(rank, scenes.BLOCKS, WORKERS):
        p = folder / f"layout{i:03}.npz"
        if not p.exists():
            d = scenes.render(i)
            d["tokens"] = correspond.encode(actor, d["top"])
            scenes.write(p, d)
        emit(scenes.BLOCK)
    seq = videos()
    for i in range(rank, len(seq), WORKERS):
        p = folder / f"video{i:04}.npz"
        if not p.exists():
            label, source, val, key = seq[i]
            rgb = clip(key)[0]
            scenes.write(
                p,
                {
                    "tokens": correspond.encode(actor, rgb),
                    "index": i,
                    "target": label,
                    "source": source,
                    "val": val,
                    "sha": array_hash(rgb),
                },
            )
        emit(16)


def layouts():
    return scenes.read_all([OUT / f"slot{i % WORKERS}" / f"layout{i:03}.npz" for i in range(scenes.BLOCKS)])


def bank():
    items = []
    hashes = {"train": set(), "val": set()}
    for i, (label, domain, valid, _) in enumerate(videos()):
        r = scenes.load(OUT / f"slot{i % WORKERS}" / f"video{i:04}.npz")
        require((r["index"], r["target"], r["source"], r["val"]) == (i, label, domain, valid), "wrong clip")
        hashes["val" if valid else "train"].add(str(r["sha"]))
        items.append(r)
    require(not hashes["train"] & hashes["val"], "shared videos")
    return {k: np.stack([r[k] for r in items]) for k in items[0]}, {k: sorted(a) for k, a in hashes.items()}


def fit(rank, emit):
    import correspond
    import point_net
    import torch

    torch.cuda.set_device(rank)
    require(torch.cuda.is_available(), "CUDA training")
    torch.set_num_threads(1)
    # Three predeclared seeds for each of detector and matcher, no test-based run selection.
    data = layouts()
    n = len(point_net.SEEDS)
    seed = point_net.SEEDS[rank % n]
    task = "detector" if rank < n else "reader"
    name = f"{task}{rank % n}"

    def notify(d):
        emit(int(d["step"]))

    if rank < n:
        params, stats = point_net.fit(data, torch.device("cuda", rank), notify, seed=seed)
    else:
        supports, hashes = bank()
        params, stats = correspond.fit(data, supports, torch.device("cuda", rank), notify, seed=seed)
        atomic(OUT / f"supports{rank % n}.json", hashes)
    path = OUT / (name + ".npz")
    scenes.write(path, params)
    reload = scenes.load(path)
    require(
        set(reload) == set(params)
        and all(np.isfinite(a).all() and np.array_equal(a, reload[k]) for k, a in params.items()),
        "reload",
    )
    atomic(OUT / (name + ".json"), dict(name=name, sha=file_hash(path), **stats))


def verify_fits():
    from point_net import SEEDS

    hashes = [read(OUT / f"supports{i}.json") for i in range(len(SEEDS))]
    require(all(a == hashes[0] for a in hashes), "support mismatch")
    fits = {}
    for task in ("detector", "reader"):
        for i, seed in enumerate(SEEDS):
            name = task + str(i)
            a = read(OUT / (name + ".json"))
            require(a["seed"] == seed and a["sha"] == file_hash(OUT / (name + ".npz")), "weight digest")
            fits[name] = a
    return fits, hashes[0]
