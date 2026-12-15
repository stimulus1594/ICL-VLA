"""Model-free pipeline check (GOAL.md 4.4, 8 M1): LeRobot actions -> action text -> the server's readout -> websocket
-> the actions the client receives, within 1 tick (tick = (max - min) / 1000 of the dimension) everywhere.

  source env_client.sh; python -m iv.fake_server --port 8101 &   # then
  python scripts/pipeline_check.py --port 8101 --out outputs/m1/pipeline_check.json

Part 1 (no network): every micro-demo of every episode (data/microdemos.json, 11,733 windows of 25 x 7) goes through
iv.text.actions_to_text and iv.text.parse_actions; plus the 8-d states of every frame through to_bins / from_bins.
Values outside the training range [min, max] (possible only outside the policy + library splits the statistics
come from) are clipped to the boundary by design; they are counted per split and excluded from the 1-tick check.
Part 2 (websocket, the official openpi client as in iv/client.py): for the plan episode of each of the 40 tasks
(iv.gt_planner.plan_episode), one request per frame t (step = t) to the fake server; the K actions it returns are
compared with the LeRobot actions of frames t..t+24 that this script reads itself from data/index/frames.npz.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from iv import text
from iv.consts import DATA, K


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from iv.build_index import load_index
    from iv.client import load_official_websocket_client
    from iv.gt_planner import plan_episode

    ix, fr = load_index()
    stats = json.load(open(DATA / "stats.json"))
    lo, hi = np.array(stats["actions_min"]), np.array(stats["actions_max"])
    tick = (hi - lo) / 1000
    slo, shi = np.array(stats["state_min"]), np.array(stats["state_max"])
    acts = fr["actions"].astype(np.float64)
    eps = {e["episode_index"]: e for e in ix["episodes"]}
    res = {"tick": tick.tolist(), "time_utc": time.strftime("%F %T", time.gmtime())}

    # part 1
    demos = json.load(open(DATA / "microdemos.json"))
    worst = np.zeros(7)
    n_txt = 0
    out_of_range = {}  # split -> [values outside [min, max], windows with one, max clip-error ticks]
    for d in demos:
        e = eps[d["episode_index"]]
        idx = np.minimum(np.arange(d["start"], d["start"] + K), e["length"] - 1)
        true = acts[e["offset"] + idx]
        dec, info = text.parse_actions(text.actions_to_text(true, stats), stats)
        assert not info["repaired"] and info["n_ints"] == 175, info
        inside = (true >= lo) & (true <= hi)
        err = np.abs(dec - true)
        worst = np.maximum(worst, np.where(inside, err, 0).max(0))
        if not inside.all():
            # outside the training range a value is clipped to the boundary: the error is the distance to it
            clip_err = np.abs(np.clip(true, lo, hi) - true)
            assert np.allclose(err[~inside], clip_err[~inside], atol=tick.max() * 0.51 + 1e-12)
            o = out_of_range.setdefault(d["split"], [0, 0, 0.0])
            o[0] += int((~inside).sum())
            o[1] += 1
            o[2] = max(o[2], float((clip_err / tick).max()))
        n_txt += 1
    st = fr["state"].astype(np.float64)
    in_range = ((st >= slo) & (st <= shi)).all(1)
    sdec = text.from_bins(text.to_bins(st, slo, shi), slo, shi)
    stick = (shi - slo) / 1000
    serr = (np.abs(sdec - st) / stick)[in_range].max(0)
    res["part1"] = {"windows": n_txt, "max_err_ticks_in_range": (worst / tick).tolist(),
                    "out_of_range": {k: {"values": v[0], "windows": v[1], "max_clip_ticks": v[2]}
                                     for k, v in out_of_range.items()},
                    "state_frames_in_range": int(in_range.sum()), "state_frames": int(len(st)),
                    "state_max_err_ticks_in_range": serr.tolist()}

    # part 2
    client = load_official_websocket_client().WebsocketClientPolicy("127.0.0.1", a.port)
    meta = client.get_server_metadata()
    worst2 = np.zeros(7)
    n_req = 0
    per_task = {}
    for t in sorted(int(k) for k in ix["tasks"]):
        ep = plan_episode(t)
        e = eps[ep]
        w = np.zeros(7)
        for f in range(e["length"]):
            req = {"observation/image": np.zeros((224, 224, 3), np.uint8),
                   "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
                   "observation/state": st[e["offset"] + f], "prompt": e["task"], "suite": "", "task_id": -1,
                   "task_index": t, "episode": t, "step": f, "query": f, "init_state": -1,
                   "cell": {"model": "fake"}, "gt_subtask": -1}
            out = client.infer(req)
            idx = np.minimum(np.arange(f, f + K), e["length"] - 1)
            true = acts[e["offset"] + idx]
            got = np.asarray(out["actions"], np.float64)
            assert got.shape == (K, 7), got.shape
            w = np.maximum(w, np.abs(got - true).max(0))
            n_req += 1
        per_task[str(t)] = {"episode": ep, "frames": e["length"], "max_err_ticks": (w / tick).tolist()}
        worst2 = np.maximum(worst2, w)
    res["part2"] = {"server": meta, "requests": n_req, "max_err_ticks": (worst2 / tick).tolist(),
                    "per_task": per_task}
    ok = bool((worst / tick <= 1.0 + 1e-9).all() and (worst2 / tick <= 1.0 + 1e-9).all())
    res["ok"] = ok
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"part 1: {n_txt} windows, max error (values inside the training range) {np.round(worst / tick, 3).tolist()}"
          f" ticks; values outside the range (clipped), per split: {res['part1']['out_of_range']}; states "
          f"{np.round(serr, 3).tolist()} ticks ({int(in_range.sum())}/{len(st)} frames in range)")
    print(f"part 2: {n_req} requests, max error {np.round(worst2 / tick, 3).tolist()} ticks; ok={ok}")


if __name__ == "__main__":
    main()
