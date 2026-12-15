"""M3 diagnostic: how well can a linear probe tell gxllll frames from hdf5 frames at the first frame of an episode,
where nothing task-related has happened yet? A high AUC means the features still carry a source cue that a success
classifier could use instead of the task state (all gxllll episodes are failures, all hdf5 demos successes).

Probe: logistic regression on the pooled features (agent + wrist) of frame 0, trained on training-task episodes
(role train), evaluated on held-out tasks (S1, S2, O1, O2) and on test_seen episodes. Run on the features before and
after the linear feature correction of M1. Writes outputs/eval/source_probe.json.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from crit import data as D
from crit.bank import BANK, role_of


def main() -> None:
    with open(f"{BANK}/episodes.json") as f:
        eps = json.load(f)
    feat = np.load(f"{BANK}/feat.npy", mmap_mode="r")
    rows = []
    for e in eps:
        if e["source"] not in ("hdf5", "gxllll"):
            continue
        e["role"] = role_of(e)
        rows.append(e)
    out = {}
    for frame in ("first", "last"):
        X_corr = np.stack([feat[e["start"] + (0 if frame == "first" else e["length"] - 1)].astype(np.float32).ravel()
                           for e in rows])
        X_raw = []
        for e in rows:
            z = np.load(D.feat_path(e["source"], e["suite"], e["task"], e["episode"]))
            i = 0 if frame == "first" else e["length"] - 1
            X_raw.append(np.concatenate([z["agent"][i], z["wrist"][i]]).astype(np.float32))
        X_raw = np.stack(X_raw)
        y = np.asarray([e["source"] == "gxllll" for e in rows])
        role = np.asarray([e["role"] for e in rows])
        for name, X in (("uncorrected", X_raw), ("corrected", X_corr)):
            tr = role == "train"
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            r = {}
            for test in ("test_seen", "test_unseen"):
                m = role == test
                r[test] = {"auc": float(roc_auc_score(y[m], clf.predict_proba(sc.transform(X[m]))[:, 1])),
                           "n_gxllll": int(y[m].sum()), "n_hdf5": int((~y[m]).sum())}
            out[f"{frame}_frame_{name}"] = r
            print(frame, name, json.dumps(r), flush=True)
    out["notes"] = __doc__
    with open(f"{D.CR}/outputs/eval/source_probe.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
