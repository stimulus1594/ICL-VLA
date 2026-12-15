"""M3 diagnostic: robot state at the first frame of hdf5 demos vs gxllll rollouts of the same task (why the first frames
of the two sources can be told apart). Per task: mean end-effector position and gripper opening at frame 0.
Writes outputs/eval/start_state_diff.json."""

from __future__ import annotations

import json

import numpy as np

from crit import data as D


def main() -> None:
    out = {"tasks": {}, "notes": __doc__}
    diffs = []
    for suite in D.GX_SUITES:
        eps = D.gx_episodes(suite)
        for task in D.task_map()[suite]:
            gx = [D.read_gx_episode(suite, e["episode_index"], decode=False)["state"][0] for e in eps if e["task"] == task][:10]
            h5 = [D.read_hdf5_demo(suite, task, k)["state"][0] for k in range(10)]
            g, h = np.mean(gx, 0), np.mean(h5, 0)
            d = float(np.linalg.norm(g[:3] - h[:3]))
            diffs.append(d)
            out["tasks"][f"{suite}/{task}"] = {"gx_eef_pos": g[:3].round(4).tolist(), "hdf5_eef_pos": h[:3].round(4).tolist(),
                                               "eef_pos_diff_m": d, "gx_gripper": g[6:].round(4).tolist(),
                                               "hdf5_gripper": h[6:].round(4).tolist()}
    out["mean_eef_pos_diff_m"] = float(np.mean(diffs))
    out["min_max_eef_pos_diff_m"] = [float(np.min(diffs)), float(np.max(diffs))]
    with open(f"{D.CR}/outputs/eval/start_state_diff.json", "w") as f:
        json.dump(out, f, indent=1)
    print(out["mean_eef_pos_diff_m"], out["min_max_eef_pos_diff_m"])


if __name__ == "__main__":
    main()
