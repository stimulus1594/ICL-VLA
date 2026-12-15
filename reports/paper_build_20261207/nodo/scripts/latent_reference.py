"""Reference curves for the hidden-goal task L1 (Proposition 3 of the paper).

Model: N visually identical candidate goals, exactly one counts as success. An attempt picks a candidate and
executes it with probability q (otherwise nothing is learned). Executing the correct candidate is a success;
executing a wrong one rules it out for later attempts.

* independent retries pick uniformly among all N candidates every time: success per attempt q / N;
* posterior sampling picks uniformly among the candidates not yet ruled out (by symmetry this is exactly
  sampling the goal from its posterior), computed by dynamic programming over the number of remaining candidates.

    python scripts/latent_reference.py        # prints the table and writes figures/latent_reference.json
"""

from __future__ import annotations

import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures" / "latent_reference.json"


def independent(n: int, q: float, k_max: int) -> list[float]:
    p = q / n
    return [1 - (1 - p) ** k for k in range(1, k_max + 1)]


def posterior_sampling(n: int, q: float, k_max: int) -> list[float]:
    alive = {n: 1.0}  # remaining candidates -> probability of not having succeeded yet
    done, cum = 0.0, []
    for _ in range(k_max):
        nxt: dict[int, float] = {}
        for m, pr in alive.items():
            done += pr * q / m                                    # executed the correct candidate
            if m > 1:
                nxt[m - 1] = nxt.get(m - 1, 0.0) + pr * q * (m - 1) / m  # executed a wrong one: ruled out
            nxt[m] = nxt.get(m, 0.0) + pr * (1 - q)                # execution failed: nothing learned
        alive = nxt
        cum.append(done)
    return cum


def main() -> None:
    rows = []
    for n, q in [(2, 0.9), (3, 0.9), (3, 0.8), (2, 0.8)]:
        ps, ind = posterior_sampling(n, q, 4), independent(n, q, 4)
        rows.append({"N": n, "q": q, "posterior_sampling": ps, "independent": ind})
        print(f"N={n} q={q}:  PS " + " / ".join(f"{100 * v:.1f}" for v in ps)
              + "   indep " + " / ".join(f"{100 * v:.1f}" for v in ind))
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
