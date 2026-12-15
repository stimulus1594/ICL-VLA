"""M3 reference for the fork ranking: score every minhao continuation only by the training success rate of its
continuation type (anchor, noise_sigma_*, single_dim_freeze, cross_demo). This uses the type label, which the critic
does not see; it shows how much of the ranking is explained by the type of perturbation alone.
Also counts branch points with mixed outcomes and the share of (success, failure) pairs whose failure is the anchor.
Writes outputs/eval/fork_rung_prior.json.
"""

from __future__ import annotations

import collections
import json

import numpy as np

from crit import data as D
from crit import metrics as Mx
from crit.bank import BANK, role_of


def main() -> None:
    with open(f"{BANK}/episodes.json") as f:
        eps = json.load(f)
    for e in eps:
        e["role"] = role_of(e)
    cont = [e for e in eps if e["source"] == "minhao" and e.get("kind") == "continuation"]
    rate = collections.defaultdict(list)
    for e in cont:
        if e["role"] == "train":
            rate[e["rung"]].append(e["success"])
    rate = {k: float(np.mean(v)) for k, v in rate.items()}
    groups = collections.defaultdict(list)
    for e in cont:
        groups[(e["task"], e["demo"], e["branch_index"])].append(e)
    out = {"train_success_rate_by_type": rate, "notes": __doc__}
    for role in ("train", "val", "test_seen", "test_unseen"):
        per, mixed, n, pairs = [], 0, 0, collections.Counter()
        for g in groups.values():
            if g[0]["role"] != role:
                continue
            n += 1
            y = np.asarray([x["success"] for x in g], bool)
            mixed += int(0 < y.sum() < len(y))
            per.append(Mx.pair_counts([rate[x["rung"]] for x in g], y))
            for a in g:
                for b in g:
                    if a["success"] and not b["success"]:
                        pairs[(a["rung"], b["rung"])] += 1
        tot = max(1, sum(pairs.values()))
        out[role] = {"branch_points": n, "mixed_outcome": mixed, "rung_prior_fork_rank": Mx.pairs_with_ci(per, 1000),
                     "share_pairs_failed_anchor": sum(v for (a, b), v in pairs.items() if b == "anchor") / tot,
                     "share_pairs_successful_anchor": sum(v for (a, b), v in pairs.items() if a == "anchor") / tot}
    with open(f"{D.CR}/outputs/eval/fork_rung_prior.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "notes"}, indent=1))


if __name__ == "__main__":
    main()
