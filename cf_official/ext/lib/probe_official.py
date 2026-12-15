"""Offline probe of the official model's use of the demonstration (GOAL_EXT.md section 5), server environment
(env_ext_server.sh), no simulator, no websocket: the policy is built and wrapped exactly as the closed-loop server
(serve_official.DemoServer from $EXT/core at official_m1 + serve_ext.setup), and every variant is a request through
DemoServer.infer, so the demo is assembled by the same code as in the closed loop.

  python -m probe_official --run run1 --out $CO/outputs/eval/ext/probe/official

Query frames: demo_swap/outputs/probe/cf_a2.json, tasks.<task>.query_frames (24 per held-out task, 8 frames from each
of 3 LeRobot episodes that are not the test demo). Observation (top and wrist image, state) and the recorded actions
come from the same LeRobot frame; the images are processed like main_incontext.py's (resize_with_pad to 224, uint8),
the state is sent as float64 (the client's dtype).
Variants (pairs as demo_swap: S1<->S2, O1<->O2, the paired task's first episode):
  task (the task's own demo), images / states / actions (that part from the pair), states_actions, all (every part
  from the pair), no_demo (demo_off: every demo mask False), no_prompt (empty instruction, own demo).
Metric (demo_swap's): first 5 predicted actions, 7 dims, env units; mae = mean |pred - recorded|, change =
mean |pred - pred(task)|. Every variant of a query frame uses the same noise: the policy's random key is set to
jax.random.key(frame index) before each call (the policy splits it once per call).
Writes <out>.json and <out>.txt.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import socket
import subprocess
import time

import numpy as np

EXT = pathlib.Path(__file__).resolve().parents[1]
CO = EXT.parent
LEROBOT = CO / ".cache" / "lerobot" / "physical-intelligence" / "libero"
PROBE_SRC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/demo_swap/outputs/probe/cf_a2.json")
TASKS = ["O2", "S1", "O1", "S2"]  # demo_swap's order
TASK_INDEX = {"S1": 35, "S2": 36, "O1": 25, "O2": 28}
PROMPT = {"S1": "pick up the black bowl on the cookie box and place it on the plate",
          "S2": "pick up the black bowl next to the plate and place it on the plate",
          "O1": "pick up the milk and place it in the basket",
          "O2": "pick up the tomato sauce and place it in the basket"}
PAIR = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}
DEMO = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821}
VARIANTS = {  # name -> (replaced parts, extra request fields)
    "task": ((), {}),
    "images": (("images",), {}),
    "states": (("states",), {}),
    "actions": (("actions",), {}),
    "states_actions": (("states", "actions"), {}),
    "all": (("images", "states", "actions"), {}),
    "no_demo": ((), {"demo_off": True}),
    "no_prompt": ((), {"prompt": ""}),
}
CF_NAMES = {"task": "all_task", "images": "img_mm", "states": "state_mm", "actions": "act_mm",
            "states_actions": "state_act_mm", "all": "all_mm", "no_demo": "no_demo"}  # demo_swap's variant names


def query_frames() -> dict[str, list[dict]]:
    d = json.loads(PROBE_SRC.read_text())
    return {k: d["tasks"][k]["query_frames"] for k in TASKS}


def read_episode(episode: int) -> dict:
    import pyarrow.parquet as pq
    from PIL import Image

    info = json.loads((LEROBOT / "meta" / "info.json").read_text())
    path = LEROBOT / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    tab = pq.read_table(path, columns=["image", "wrist_image", "state", "actions", "frame_index"])
    fi = np.asarray(tab.column("frame_index").to_pylist())
    assert np.array_equal(fi, np.arange(len(fi)))

    def img(col, i):
        return np.asarray(Image.open(io.BytesIO(tab.column(col)[i].as_py()["bytes"])).convert("RGB"))

    return {"length": len(fi), "img": img, "state": np.asarray(tab.column("state").to_pylist(), dtype=np.float32),
            "actions": np.asarray(tab.column("actions").to_pylist(), dtype=np.float32)}


def git_describe(path) -> str:
    r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                       text=True, timeout=60)
    return r.stdout.strip() or "unknown"


def main() -> None:
    import jax
    import serve_ext
    import serve_official
    from openpi_client import image_tools

    p = argparse.ArgumentParser()
    p.add_argument("--run", default="run1", choices=["run1", "run2", "run3"])
    p.add_argument("--out", required=True, help="output path without extension")
    args = p.parse_args()
    srv = serve_official.DemoServer.create(args.run, port=0)
    serve_ext.setup(srv)
    out = {"run": args.run, "host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "server": srv.info, "ext_version": git_describe(EXT), "ext_core_version": git_describe(EXT / "core"),
           "query_frames_source": str(PROBE_SRC),
           "metric": "first 5 predicted actions (7 dims, env units): mae = mean |pred - recorded|, change = mean "
                     "|pred - pred(task)|; every variant of a query frame uses the same noise (policy key = "
                     "jax.random.key(frame index) before each call)",
           "variants": {k: {"replaced_parts": list(v[0]), "extra": v[1]} for k, v in VARIANTS.items()},
           "tasks": {}}
    lines = []
    frames_all = query_frames()
    cache: dict[int, dict] = {}
    for key in TASKS:
        ti, own, other = TASK_INDEX[key], DEMO[key], DEMO[PAIR[key]]
        res = {k: {"mae": [], "change": []} for k in VARIANTS}
        sources = {}
        for q in frames_all[key]:
            ep = q["lerobot_episode"]
            if ep not in cache:
                cache[ep] = read_episode(ep)
            e = cache[ep]
            assert e["length"] == q["length"], (ep, e["length"], q["length"])
            s = int(q["frame"])
            img = image_tools.convert_to_uint8(image_tools.resize_with_pad(e["img"]("image", s), 224, 224))
            wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(e["img"]("wrist_image", s), 224, 224))
            base = {"observation/image": img, "observation/wrist_image": wrist,
                    "observation/state": e["state"][s].astype(np.float64), "prompt": PROMPT[key], "task_index": ti,
                    "split": "test"}
            gt = e["actions"][s:s + 5, :7].astype(np.float64)
            pred = {}
            for name, (parts, extra) in VARIANTS.items():
                req = dict(base, **extra)
                if parts:
                    req["demo_parts"] = {pp: (other if pp in parts else own) for pp in ("images", "states", "actions")}
                srv.policy._rng = jax.random.key(s)
                r = srv.infer(req)
                pred[name] = np.asarray(r["actions"], dtype=np.float64)[:5, :7]
                sources[name] = r["demo_source"]
            for name in VARIANTS:
                res[name]["mae"].append(float(np.abs(pred[name] - gt).mean()))
                res[name]["change"].append(float(np.abs(pred[name] - pred["task"]).mean()))
        out["tasks"][key] = {
            "task_index": ti, "demo_episode": own, "paired_episode": other, "query_frames": frames_all[key],
            "demo_sources": sources,
            "mean": {k: {"mae": float(np.mean(v["mae"])), "change": float(np.mean(v["change"]))} for k, v in res.items()},
            "per_frame": res,
        }
        m = out["tasks"][key]["mean"]
        line = f"official {args.run} {key}: " + " | ".join(f"{k}: MAE {m[k]['mae']:.4f}, change {m[k]['change']:.4f}"
                                                           for k in VARIANTS)
        lines.append(line)
        print(line, flush=True)
    keys = list(out["tasks"])
    n = len(frames_all[keys[0]])
    table = ["", f"mean change of the first 5 predicted actions vs task (official {args.run}, {n} query frames per task)",
             "| variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    table += [f"| {k} | " + " | ".join(f"{out['tasks'][t]['mean'][k]['change']:.4f}" for t in keys) + " |"
              for k in VARIANTS]
    table += ["", f"MAE of the first 5 predicted actions vs the recorded actions (official {args.run})",
              "| variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    table += [f"| {k} | " + " | ".join(f"{out['tasks'][t]['mean'][k]['mae']:.4f}" for t in keys) + " |"
              for k in VARIANTS]
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(f"{args.out}.json").write_text(json.dumps(out, indent=1))
    pathlib.Path(f"{args.out}.txt").write_text("\n".join(lines + table) + "\n")
    print("\n".join(table), flush=True)


if __name__ == "__main__":
    main()
