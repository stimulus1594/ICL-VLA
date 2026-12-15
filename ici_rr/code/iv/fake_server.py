"""Fake policy server that replays a demonstration's actions (GOAL.md 4.4, the model-free pipeline check; 8 M1).

  python -m iv.fake_server --port 8100

For a request of task T (LeRobot task_index) at policy step t, it takes the task's plan episode (iv.gt_planner:
library position 0, or the held-out task's L1 episode), the K = 25 actions from frame t (the last one repeated past
the end), turns them into the action text of the policy (iv.text.actions_to_text with data/stats.json), reads that
text back with the policy server's readout (iv.text.parse_actions) and sends the decoded actions. It also sends the
original float actions (info.true_actions) so the client side can check the round trip, and an info record shaped
like the real server's (T_sub, retrieved demos, confidence, repaired, timings). Sessions reset on a new episode
number like the real server's. numpy only: runs in either environment.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from iv import text
from iv.consts import DATA, K


class FakeBackend:
    def __init__(self):
        from iv.build_index import load_index

        ix, fr = load_index()
        self.eps = {e["episode_index"]: e for e in ix["episodes"]}
        self.actions = fr["actions"]
        self.stats = json.load(open(DATA / "stats.json"))
        self.segments = json.load(open(DATA / "segments.json"))
        self.n_requests = 0

    def metadata(self) -> dict:
        return {"ici_vla": {"models": ["fake"], "backend": "fake_server (replays the plan episode's actions)",
                            "checkpoint": None, "iv_version": None}}

    def new_session(self) -> dict:
        return {"episode": None, "n_episodes": 0}

    def infer(self, session: dict, req: dict) -> dict:
        from iv.gt_planner import plan_episode

        t0 = time.time()
        self.n_requests += 1
        if req["episode"] != session["episode"]:
            session.update(episode=req["episode"], n_episodes=session["n_episodes"] + 1, last_conf=None)
        ep = plan_episode(int(req["task_index"]))
        e = self.eps[ep]
        idx = np.minimum(np.arange(req["step"], req["step"] + K), e["length"] - 1)
        true = self.actions[e["offset"] + idx].astype(np.float64)
        txt = text.actions_to_text(true, self.stats)
        dec, rinfo = text.parse_actions(txt, self.stats)
        segs = self.segments[str(ep)]["segments"]
        f = min(int(req["step"]), e["length"] - 1)
        sub = next(j for j, s in enumerate(segs) if s["start"] <= f < s["end"])
        info = {"t_sub": f"(fake) segment {sub}", "subtask": sub, "retrieved": [], "confidence": 1.0,
                "retrieved_now": req["query"] == 0, "repaired": rinfo["repaired"], "readout": rinfo,
                "gen_seconds": round(time.time() - t0, 4), "replay_episode": ep, "true_actions": true.tolist(),
                "session_episodes": session["n_episodes"]}
        return {"actions": dec, "info": info, "episode": req["episode"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    from iv.wsserver import Server

    Server(FakeBackend(), port=a.port).serve_forever()


if __name__ == "__main__":
    main()
