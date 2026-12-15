"""M2a (GOAL.md 3.3, 4.1): the official evaluation client code_official/examples/libero/main_incontext.py, unchanged,
run with runpy in our conda env (env_official_client.sh), against the official server (serve_official.py --official).

  python -m m2a_client --render <colorspace_linear|default> [--keep_videos 5] -- <main_incontext.py arguments>

In-process additions, no official file is changed:
  - --render colorspace_linear: eicl.cf_colorspace_eval.patch_texture_colorspace() before main_incontext.py is run
    (mujoco 3.8.1 renders one LIBERO texture as sRGB; the patch gives the training data's colours). default: none.
  - imageio.mimwrite, which main_incontext.py calls once per episode with
    <video_out_path>/rollout_<task>_ep<NNN>_<success|failure>.mp4, is wrapped: every call is recorded (task, episode,
    success, number of replay frames = policy steps executed) into <results_out_path without .json>.episodes.json, and
    the video is written only for the first --keep_videos episodes of every task (GOAL.md 4.1: keep the first 5).
    The success flag is main_incontext.py's `done` (the suffix of the file name); its results JSON keeps only counts.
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

CO = pathlib.Path(__file__).resolve().parents[1]
MAIN = CO / "code_official" / "examples" / "libero" / "main_incontext.py"
VIDEO_RE = re.compile(r"rollout_(?P<task>.+)_ep(?P<ep>\d{3})_(?P<suffix>success|failure)\.mp4$")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        k = argv.index("--")
        own, rest = argv[:k], argv[k + 1:]
    else:
        own, rest = argv, []
    p = argparse.ArgumentParser(prog="m2a_client")
    p.add_argument("--render", choices=["colorspace_linear", "default"], required=True)
    p.add_argument("--keep_videos", type=int, default=5)
    args = p.parse_args(own)
    results = None
    for i, a in enumerate(rest):
        if a.startswith("--results-out-path="):
            results = a.split("=", 1)[1]
        elif a == "--results-out-path" and i + 1 < len(rest):
            results = rest[i + 1]
    if not results:
        raise SystemExit("pass --results-out-path to main_incontext.py (the episode record is written next to it)")
    if args.render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    import imageio

    orig_mimwrite = imageio.mimwrite
    episodes: list[dict] = []
    t0 = time.time()

    def mimwrite(uri, ims, *a, **k):
        m = VIDEO_RE.search(str(uri))
        if m is None:
            return orig_mimwrite(uri, ims, *a, **k)
        ep = int(m["ep"])
        frames = list(ims)
        episodes.append({"task": m["task"].replace("_", " "), "episode": ep, "success": m["suffix"] == "success",
                         "replay_frames": len(frames), "video_kept": ep < args.keep_videos,
                         "time_utc": time.strftime("%F %T", time.gmtime()), "elapsed_s": round(time.time() - t0, 1)})
        print(f"[m2a_client] episode {ep} {m['suffix']} frames {len(frames)}", flush=True)
        if ep < args.keep_videos:
            return orig_mimwrite(uri, frames, *a, **k)
        return None

    imageio.mimwrite = mimwrite
    import eicl  # noqa: F401  (embodied_icl on PYTHONPATH; recorded below)
    import libero.libero as ll

    sys.argv = [str(MAIN)] + rest
    runpy.run_path(str(MAIN), run_name="__main__")
    out = pathlib.Path(results).with_suffix(".episodes.json")
    out.write_text(json.dumps({
        "client": "code_official/examples/libero/main_incontext.py (runpy, unchanged)", "argv": rest,
        "render": args.render, "keep_videos": args.keep_videos, "host": socket.gethostname(),
        "libero": ll.__file__, "main_incontext": str(MAIN),
        "note": "success = main_incontext.py's done (file-name suffix); replay_frames = policy steps executed "
                "(= steps + 1 for a success, max_steps for a timeout)",
        "num_episodes": len(episodes), "episodes": episodes}, indent=1))
    print(f"[m2a_client] wrote {out} ({len(episodes)} episodes)", flush=True)


if __name__ == "__main__":
    main()
