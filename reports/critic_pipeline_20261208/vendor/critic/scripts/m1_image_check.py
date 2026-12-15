"""M1 check of the image unification (GOAL.md section 1).

1. gxllll vs hdf5, first frames of the same task: for up to 5 gxllll episodes per task, mean absolute pixel difference
   (0-255) to the nearest of the first frames of hdf5 demos 0-19, for
     raw        = 2x2 area downsample, no rotation
     rot180     = rotated by 180 degrees, 2x2 area downsample
     unified    = rotated back + translator (crit.translate)
   and the hdf5-to-hdf5 baseline (each of demos 0-19 to the nearest other one).
2. Minhao vs hdf5, same demo and step: history_<t>[j] against hdf5 obs[j] (both are the observation after demo action j;
   the minhao prefix is a fresh replay from the recorded initial state, so it drifts later on), raw and unified.
3. The same comparisons in SigLIP feature space (cosine similarity of pooled features).
Writes outputs/eval/image_check.json and outputs/report/figures/image_unification.png.
"""

from __future__ import annotations

import json
import os

import numpy as np

from crit import data as D
from crit.siglip import SiglipEncoder
from crit.translate import Unifier


def down2(x):
    x = x.astype(np.float32)
    return x.reshape(x.shape[0], x.shape[1] // 2, 2, x.shape[2] // 2, 2, 3).mean(axis=(2, 4))


def nearest(a, refs):
    d = np.abs(a[None].astype(np.float32) - refs.astype(np.float32)).mean(axis=(1, 2, 3))
    i = int(np.argmin(d))
    return float(d[i]), i


def nearest_other(refs, i):
    """Index (into refs) of the nearest frame other than refs[i]."""
    d = np.abs(refs[i][None].astype(np.float32) - refs.astype(np.float32)).mean(axis=(1, 2, 3))
    d[i] = np.inf
    return float(d.min()), int(np.argmin(d))


def cos(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))


def main() -> None:
    uni = Unifier()
    enc = SiglipEncoder(batch=64)
    out = {"gx_first_frames": [], "mh_history": [], "notes": __doc__}
    fig_rows = []
    for suite in D.GX_SUITES:
        eps = D.gx_episodes(suite)
        for task in D.task_map()[suite]:
            h5 = {cam: np.stack([D.read_hdf5_demo(suite, task, k)[cam][0] for k in range(20)]) for cam in ("agent", "wrist")}
            mine = [e for e in eps if e["task"] == task][:5]
            rec = {"suite": suite, "task": task, "heldout": D.is_heldout_task(suite, task), "n": len(mine)}
            for cam in ("agent", "wrist"):
                base = [nearest_other(h5[cam], i)[0] for i in range(20)]
                g = np.stack([D.read_gx_episode(suite, e["episode_index"])[cam][0] for e in mine])
                raw = down2(g)
                rot = down2(g[:, ::-1, ::-1])
                unified = uni(g, "gxllll", cam)
                f_h5 = enc(h5[cam])[0]
                f_rot = enc(np.clip(np.round(rot), 0, 255).astype(np.uint8))[0]
                f_uni = enc(unified)[0]
                r = {"hdf5_hdf5": float(np.mean(base)),
                     "raw": float(np.mean([nearest(x, h5[cam])[0] for x in raw])),
                     "rot180": float(np.mean([nearest(x, h5[cam])[0] for x in rot])),
                     "unified": float(np.mean([nearest(x, h5[cam])[0] for x in unified]))}
                # feature space: cosine to the pixel-nearest hdf5 first frame
                idx = [nearest(x, h5[cam])[1] for x in unified]
                r["cos_rot180"] = float(np.mean([cos(f_rot[j], f_h5[i]) for j, i in enumerate(idx)]))
                r["cos_unified"] = float(np.mean([cos(f_uni[j], f_h5[i]) for j, i in enumerate(idx)]))
                r["cos_hdf5_hdf5"] = float(np.mean([cos(f_h5[i], f_h5[nearest_other(h5[cam], i)[1]]) for i in range(20)]))
                rec[cam] = r
                if task == D.task_map()["libero_object"][0] and cam in ("agent", "wrist"):
                    fig_rows.append(("gxllll " + cam, h5[cam][idx[0]], np.clip(np.round(rot[0]), 0, 255).astype(np.uint8), unified[0]))
            out["gx_first_frames"].append(rec)
            print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in rec.items() if k != "task"}), task[:40], flush=True)
    for task in D.mh_tasks():
        for k in (0, 20, 45):
            res = D.mh_result(task, k)
            t = int(res["branch_indices"][0])
            hist = D.read_mh_history(task, k, t)
            d = D.read_hdf5_demo("libero_spatial", task, k)
            rec = {"task": task, "demo": k, "branch_index": t, "heldout_task": D.is_heldout_task("libero_spatial", task)}
            for cam in ("agent", "wrist"):
                js = [j for j in (0, 1, 2, 5, 10) if j < t]
                raw = hist[cam][js]
                unified = uni(raw, "minhao", cam)
                ref = d[cam][js]
                f_ref, f_raw, f_uni = enc(ref)[0], enc(raw)[0], enc(unified)[0]
                rec[cam] = {"steps": js,
                            "raw": [float(np.abs(raw[i].astype(np.float32) - ref[i]).mean()) for i in range(len(js))],
                            "unified": [float(np.abs(unified[i].astype(np.float32) - ref[i]).mean()) for i in range(len(js))],
                            "cos_raw": [cos(f_raw[i], f_ref[i]) for i in range(len(js))],
                            "cos_unified": [cos(f_uni[i], f_ref[i]) for i in range(len(js))]}
                if k == 0 and task == D.mh_tasks()[0]:
                    fig_rows.append(("minhao " + cam, ref[0], raw[0], unified[0]))
            out["mh_history"].append(rec)
    # summaries
    s = {}
    for cam in ("agent", "wrist"):
        for suite in D.GX_SUITES:
            rs = [r[cam] for r in out["gx_first_frames"] if r["suite"] == suite]
            s[f"gx_{suite}_{cam}"] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        rs = [r[cam] for r in out["mh_history"]]
        s[f"mh_{cam}_step0"] = {k: float(np.mean([r[k][0] for r in rs])) for k in ("raw", "unified", "cos_raw", "cos_unified")}
        s[f"mh_{cam}_all_steps"] = {k: float(np.mean([np.mean(r[k]) for r in rs])) for k in ("raw", "unified", "cos_raw", "cos_unified")}
    out["summary"] = s
    os.makedirs(f"{D.CR}/outputs/eval", exist_ok=True)
    with open(f"{D.CR}/outputs/eval/image_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(s, indent=1))
    # figure: upright view (rotated by 180 degrees for display)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(fig_rows), 3, figsize=(7.5, 2.6 * len(fig_rows)))
    for r, (name, ref, raw, uni_img) in enumerate(fig_rows):
        for c, (img, title) in enumerate(((ref, "hdf5"), (raw, f"{name.split()[0]} raw"), (uni_img, "unified"))):
            axes[r, c].imshow(img[::-1, ::-1])
            axes[r, c].set_title(f"{title} ({name.split()[1]})", fontsize=8)
            axes[r, c].axis("off")
    plt.tight_layout()
    os.makedirs(f"{D.CR}/outputs/report/figures", exist_ok=True)
    plt.savefig(f"{D.CR}/outputs/report/figures/image_unification.png", dpi=110)


if __name__ == "__main__":
    main()
