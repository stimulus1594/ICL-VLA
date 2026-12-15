"""Score profiles f(o_t, g_k) of the trained critic for a few test demos, recomputed on CPU with the critic's own code
(critic/lib, imported read only) and checked against the evaluation's recorded boundaries."""

from __future__ import annotations

import sys
import warnings

import numpy as np

from data import CR

sys.path.insert(0, str(CR / "lib"))
warnings.filterwarnings("ignore")


def profiles(d: dict, examples: list[dict]) -> list[dict]:
    import torch

    from crit import bank as B
    from crit.evaluate import Evaluator, Scorer
    from crit.train import load_model

    class LazyBank(B.Bank):
        """The evaluation's feature bank on the CPU; the 9.5 GB feature array stays memory-mapped."""

        def __init__(self):
            super().__init__(device="cpu", load_feat=False)
            self.feat = torch.from_numpy(np.load(f"{B.BANK}/feat.npy", mmap_mode="r"))

    bank = LazyBank()
    model, cfg = load_model("critic", device="cpu")
    ev = Evaluator(bank)
    sc = Scorer("critic", bank, model, cfg)  # action-free readout, as in the main evaluation
    cal = d["metrics"]["methods"]["critic"]["calibration"]
    out = []
    for x in examples:
        e = bank.eps[x["id"]]
        ref = ev.ref_of(e["suite"], e["task"], e.get("demo") if e["source"] == "hdf5" else None)
        S = sc.scores(e["id"], ev.goals(ref))
        S_ref = sc.scores(ref, ev.goals(ref))
        det, p = ev.readout("critic", S, S_ref, ref, cal["mode"], cal["param"], len(S))
        rec = d["curves"]["critic"][str(e["id"])]["det"]
        out.append({**x, "ref": ref, "S": S, "det": det, "p": np.asarray(p), "det_matches_eval": list(det) == list(rec),
                    "rec_det": rec})
    return out
