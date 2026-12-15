"""Monte Carlo check of Proposition (weights of the least-squares policy) in the linear-Gaussian model of Sec. 3.

  python paper/scripts/check_linear_model.py   -> paper/generated/linear_model_check.json
"""

import json
import pathlib

import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / "generated" / "linear_model_check.json"


def closed(p, sd, so):
    D = (1 + (1 - p) * sd ** 2) * (1 + so ** 2) - (1 - p) ** 2
    return (1 - p) * so ** 2 / D, (p * (2 - p) + (1 - p) * sd ** 2) / D


def monte_carlo(p, sd, so, rng, n=2_000_000):
    z = rng.standard_normal(n)
    coupled = rng.random(n) >= p
    d = np.where(coupled, z + sd * rng.standard_normal(n), rng.standard_normal(n))
    o = z + so * rng.standard_normal(n)
    return np.linalg.lstsq(np.stack([d, o], 1), z, rcond=None)[0]


def main():
    rng = np.random.default_rng(0)
    rows = []
    for p, sd, so in [(0, 0.05, 0.3), (0.05, 0.05, 0.3), (0.25, 0.05, 0.3), (0, 0.2, 0.3), (0, 0.4, 0.3), (1, 0.05, 0.3),
                      (0.1, 0.0, 0.5)]:
        a, b = closed(p, sd, so)
        ma, mb = monte_carlo(p, sd, so, rng)
        rows.append({"p": p, "sigma_delta": sd, "sigma_o": so, "closed": [round(a, 4), round(b, 4)],
                     "monte_carlo": [round(float(ma), 4), round(float(mb), 4)]})
        print(rows[-1])
    pstar = {so: (2 + so ** 2 - np.sqrt(4 + so ** 4)) / 2 for so in (0.1, 0.3, 0.5)}
    id_rows = []  # Proposition (memorised and matched identity)
    for n, q, s, sc in [(4, 0.4, 0.0, 0.5), (4, 0.4, 0.5, 0.5), (4, 0.4, 1.0, 0.5), (4, 0.4, 3.0, 0.5), (4, 0.1, 3.0, 0.5),
                        (7, 0.4, 1.0, 0.3)]:
        v = (1 / n) * (1 - 1 / n)
        D = v * sc ** 2 + q * s ** 2 * (v + sc ** 2)
        a, b = v * sc ** 2 / D, q * s ** 2 * v / D
        N = 2_000_000
        y = (rng.random(N) < 1 / n).astype(float)
        m = y + np.where(rng.random(N) < q, s * rng.standard_normal(N), 0.0)
        c = y + sc * rng.standard_normal(N)
        w = np.linalg.lstsq(np.stack([np.ones(N), m, c], 1), y, rcond=None)[0][1:]
        id_rows.append({"n": n, "q": q, "s": s, "sigma_c": sc, "closed": [round(a, 4), round(b, 4)],
                        "monte_carlo": [round(float(w[0]), 4), round(float(w[1]), 4)]})
        print(id_rows[-1])
    OUT.write_text(json.dumps({"rows": rows, "p_star": {str(k): round(float(v), 4) for k, v in pstar.items()},
                               "identity_rows": id_rows}, indent=1))
    print("p*", pstar)


if __name__ == "__main__":
    main()
