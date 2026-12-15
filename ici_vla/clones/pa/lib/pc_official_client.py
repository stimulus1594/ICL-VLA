"""The official evaluation client code_official/examples/libero/main.py, unchanged, run with runpy in our conda env
(env_official_client.sh) against a lib/pc_serve.py server (pi0_check GOAL.md 3.6, "official client").

  python -m pc_official_client --render <colorspace_linear|default> [--keep_videos 5] -- <main.py arguments>

Copied from $PA/cfo/lib/m2a_client.py (cf_official official_m1 = 176de5b; there for main_incontext.py) and adapted to
main.py. In-process additions, no official file is changed:
  - --render colorspace_linear: eicl.cf_colorspace_eval.patch_texture_colorspace() before main.py runs (mujoco 3.8.1
    renders one LIBERO texture as sRGB; the patch gives the training data's colours). default: none.
  - imageio.mimwrite, which main.py calls once per episode with <video_out_path>/rollout_<task>_<success|failure>.mp4
    (no episode number: every episode of a task overwrites the file of the same outcome), is wrapped: every call is
    recorded (task, episode = running count per task, success, number of replay frames = policy steps executed) into
    <results_out_path without .json>.episodes.json, and the video of the first --keep_videos episodes of every task is
    written as rollout_<task>_ep<NNN>_<success|failure>.mp4 (later episodes: no video). success = main.py's `done`
    (the file-name suffix); its results JSON keeps only counts per task.
  - openpi_client.websocket_client_policy.WebsocketClientPolicy (the official class main.py imports) is wrapped:
    the server metadata it receives on connect (pc_serve: model, step, checkpoint, versions) and, per task, the
    inference count and the server_prompt / server_step response fields go into the same .episodes.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import runpy
import socket
import sys
import time

CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")
MAIN = CO / "code_official" / "examples" / "libero" / "main.py"
VIDEO_RE = re.compile(r"rollout_(?P<task>.+)_(?P<suffix>success|failure)\.mp4$")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        k = argv.index("--")
        own, rest = argv[:k], argv[k + 1:]
    else:
        own, rest = argv, []
    p = argparse.ArgumentParser(prog="pc_official_client")
    p.add_argument("--render", choices=["colorspace_linear", "default"], required=True)
    p.add_argument("--keep_videos", type=int, default=5)
    args = p.parse_args(own)
    results = None
    for i, a in enumerate(rest):
        if a.startswith("--args.results-out-path="):
            results = a.split("=", 1)[1]
        elif a == "--args.results-out-path" and i + 1 < len(rest):
            results = rest[i + 1]
    if not results:
        raise SystemExit("pass --args.results-out-path to main.py (the episode record is written next to it)")
    if args.render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    import imageio

    orig_mimwrite = imageio.mimwrite
    episodes: list[dict] = []
    per_task: dict[str, int] = {}
    server: dict = {"metadata": None, "tasks": {}}
    t0 = time.time()

    def mimwrite(uri, ims, *a, **k):
        m = VIDEO_RE.search(str(uri))
        if m is None:
            return orig_mimwrite(uri, ims, *a, **k)
        task = m["task"].replace("_", " ")
        ep = per_task.get(task, 0)
        per_task[task] = ep + 1
        frames = list(ims)
        keep = ep < args.keep_videos
        episodes.append({"task": task, "episode": ep, "success": m["suffix"] == "success",
                         "replay_frames": len(frames), "video_kept": keep,
                         "time_utc": time.strftime("%F %T", time.gmtime()), "elapsed_s": round(time.time() - t0, 1)})
        print(f"[pc_official_client] {task} episode {ep} {m['suffix']} frames {len(frames)}", flush=True)
        if keep:
            path = pathlib.Path(uri)
            return orig_mimwrite(path.with_name(f"rollout_{m['task']}_ep{ep:03d}_{m['suffix']}.mp4"), frames, *a, **k)
        return None

    imageio.mimwrite = mimwrite

    import openpi_client.websocket_client_policy as wcp

    base = wcp.WebsocketClientPolicy

    class RecordingClient(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            server["metadata"] = (self.get_server_metadata() or {}).get("pi0_check_a")

        def infer(self, obs):
            out = super().infer(obs)
            t = server["tasks"].setdefault(str(obs.get("prompt")), {"num_inferences": 0, "server_prompts": {},
                                                                    "server_steps": {}, "request_fields": None})
            t["num_inferences"] += 1
            t["request_fields"] = sorted(obs)
            for f, key in (("server_prompt", "server_prompts"), ("server_step", "server_steps")):
                v = str(out.get(f))
                t[key][v] = t[key].get(v, 0) + 1
            return out

    wcp.WebsocketClientPolicy = RecordingClient
    import eicl  # noqa: F401  (embodied_icl on PYTHONPATH; recorded below)
    import libero.libero as ll

    sys.argv = [str(MAIN)] + rest
    runpy.run_path(str(MAIN), run_name="__main__")
    out = pathlib.Path(results).with_suffix(".episodes.json")
    out.write_text(json.dumps({
        "client": "code_official/examples/libero/main.py (runpy, unchanged)", "argv": rest,
        "render": args.render, "keep_videos": args.keep_videos, "host": socket.gethostname(),
        "libero": ll.__file__, "main": str(MAIN), "server": server,
        "note": "success = main.py's done (file-name suffix); episode = running count per task (init state index); "
                "replay_frames = policy steps executed (= steps + 1 for a success, max_steps for a timeout)",
        "num_episodes": len(episodes), "episodes": episodes}, indent=1))
    print(f"[pc_official_client] wrote {out} ({len(episodes)} episodes)", flush=True)


if __name__ == "__main__":
    main()
