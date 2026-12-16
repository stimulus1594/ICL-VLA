"""Read-only review of the planned 37 degree endpoints. Requires NumPy, no JAX."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from controls import direction_gain
from plan import (ARMS, DONORS, TASKS, TEST, bank_ids, donor_task, fingerprint,
                  require, source_id)

LABELS = ("A_sign_above_chance_pp", "B_response_gain", "B_command_gain",
          "C_cross_same_minus_flip_pp", "C_cross_same_minus_empty_pp")


def checksum(s):
    require(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s), "invalid SHA-256")
    return s


def read(root, name, expected, signed):
    data = {}
    for n, line in enumerate((root/name).read_text().splitlines(), 1):
        row = json.loads(line)
        key = (row["task"], row["init"])
        if signed:
            key += (row["theta"],)
        require(key in expected and key not in data, f"{name} line {n}: {key}")
        data[key] = row
    require(set(data) == expected, f"{name}: missing {len(expected-set(data))} rows")
    return data


def bit(x):
    require(type(x) is bool, "use JSON true/false")
    return int(x)


def bank_index(rows):
    accepted = {}
    for task in TASKS:
        eligible = []
        for i in DONORS:
            two = [rows[task, i, a] for a in (-37, 37)]
            for row in two:
                checksum(row["history_sha256"])
            require(two[0]["scene"] == two[1]["scene"] and two[0]["scene"], "donor reset")
            if sum(bit(r["first_success"]) for r in two) == 0:
                eligible.append(i)
        accepted[task] = bank_ids(eligible)
    return accepted


def effect(values, seed=3716):
    # Keep both signs of a scene in one block, including scenes with zero retries.
    # The denominator is the number of eligible signed queries, not the number of scenes.
    a = np.array([values[t,i] for t in TASKS for i in TEST], dtype=float).reshape(6,15,2)
    x, n = a[:,:,0], a[:,:,1]
    if n.sum() == 0:
        return {"n": 0, "p_raw": 1., "estimable": False}
    rng = np.random.default_rng(seed)
    ix = rng.integers(0,15,(5000,6,15))
    num, den = [v[np.arange(6)[None,:,None], ix].sum(axis=(1,2)) for v in (x,n)]
    valid = den > 0
    ci = np.quantile(num[valid]/den[valid], [.025,.975]).tolist() if valid.any() else None
    contrast = x.sum()
    nz = x[x != 0]
    hits = 0
    for _ in range(50):
        null = ((2*rng.integers(0,2,(1000,len(nz)))-1)*nz).sum(axis=1)
        hits += int(np.count_nonzero(np.abs(null) >= abs(contrast)-1e-12))
    return dict(n=int(n.sum()), estimate=float(contrast/n.sum()), ci95=ci,
                boot_valid=int(valid.sum()), p_raw=(1+hits)/50001, estimable=True,
                nonzero_scenes=len(nz))


def holm(ps):
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out = [1.0]*len(ps)
    last = 0.
    for j, i in enumerate(order):
        last = max(last, min(1., ps[i]*(len(ps)-j)))
        out[i] = last
    return out


def review(root):
    meta = json.loads((root/"meta.json").read_text())
    role = meta["role"]
    require(role in ("A","B","C") and meta["protocol"] == fingerprint(), "protocol/role")
    expected_hash = json.loads(Path(__file__).with_name("inputs.json").read_text())["checkpoint_sha256"]
    require(checksum(meta["checkpoint_sha256"]) == expected_hash,"unexpected E51-H parameters")
    expected = {(t,i) for t in TASKS for i in TEST}
    if role == "C":
        expected = {(*k,z) for k in expected for z in (-37,37)}
    rows = read(root,"primary.jsonl",expected,role=="C")
    out = {"role":role, "groups":90, "rows":len(rows)}
    provenance = {}
    estimates = {}
    if role in ("A","B"):
        for key,row in rows.items():
            hashes = tuple(map(checksum,(row["u0"],row["r_minus"],row["r_plus"],row["query"])))
            require(hashes[1] != hashes[2], f"R histories identical at {key}")
            provenance[key] = hashes
    if role == "A":
        v = {}
        err = []
        for k,row in rows.items():
            p = np.array([row["pred_minus"],row["pred_plus"]],dtype=float)
            require(p.shape==(2,) and np.isfinite(p).all(), "bad test predictions")
            v[k] = (float(25*(np.sign(p[1])-np.sign(p[0]))), 1)
            err.extend(abs(p-[-37,37]))
        estimates[LABELS[0]] = effect(v)
        out.update(mae_deg=float(np.mean(err)), sign_accuracy=0.5+estimates[LABELS[0]]["estimate"]/100)
    elif role == "B":
        for j, kind in enumerate(("R","U")):
            v = {}
            low = 0
            for k,row in rows.items():
                gain, bad = direction_gain(row["empty"],row[kind+"_minus"],row[kind+"_plus"])
                low += bad
                v[k] = (gain,1)
            estimates[LABELS[j+1]] = dict(effect(v), small_norm=low)
    else:
        bank = read(root,"bank.jsonl",{(t,i,z) for t in TASKS for i in DONORS for z in (-37,37)},True)
        pools = bank_index(bank)
        out.update(bank=pools, first_failures=0)
        v = {k:[0.,0] for k in {(t,i) for t in TASKS for i in TEST}}
        w = {k:[0.,0] for k in v}
        counts, wins = Counter(), Counter()
        missing = Counter()
        for (t,i,z),row in rows.items():
            require(row["scene"] and row["scene"] == rows[t,i,-z]["scene"], "target reset")
            arms = row["arms"]
            if bit(row["first_success"]):
                require(arms == {}, "unexpected retry after success")
                continue
            out["first_failures"] += 1
            expected_arms = set(ARMS)
            for label,source in (("within",t),("cross",donor_task(t))):
                d = source_id(i,pools[source])
                if d is None:
                    expected_arms -= {label+"_same",label+"_flip"}
                    if label == "cross":
                        expected_arms -= {"late_same","late_flip"}
                    missing[label] += 1
                for suffix, a in (("same",z),("flip",-z)):
                    name = label+"_"+suffix
                    if d is not None:
                        ref = bank[source,d,a]["history_sha256"]
                        require(row["sources"][name] == ref, f"wrong donor {t} {i} {z} {name}")
                        if label == "cross":
                            require(row["sources"]["late_"+suffix] == ref,"late donor")
            require(set(arms)==expected_arms, f"arm set {t} {i} {z}")
            for a,b in arms.items():
                counts[a] += 1
                wins[a] += bit(b)
            if "cross_same" in arms:
                for vs, control in ((v,"cross_flip"),(w,"empty")):
                    vs[t,i][0] += 100*(int(arms["cross_same"])-int(arms[control]))
                    vs[t,i][1] += 1
        estimates[LABELS[3]] = effect(v)
        estimates[LABELS[4]] = effect(w)
        if missing["cross"]:
            for e in estimates.values():
                e.update(estimable=False, p_raw=1., reason="missing cross-task history, descriptive only")
        out.update(missing=dict(missing), arms={a:[wins[a],counts[a]] for a in ARMS})
    out["effects"] = estimates
    return meta, out, provenance


def combine(roots):
    seen = {}
    probes = {}
    checkpoints = set()
    results = {}
    for root in roots:
        meta,out,hashes = review(root)
        role = out["role"]
        require(role not in seen, "duplicate role")
        checkpoints.add(meta["checkpoint_sha256"])
        seen[role] = out
        probes[role] = hashes
        results.update(out["effects"])
    require(len(checkpoints)==1, "mixed checkpoints")
    if "A" in seen and "B" in seen:
        require(probes["A"]==probes["B"], "A/B source or query mismatch, audit before pooling")
    complete = set(seen)==set("ABC") and all(v["estimable"] for v in results.values())
    if complete:
        adjusted = holm([results[x]["p_raw"] for x in LABELS])
        for x,p in zip(LABELS,adjusted):
            results[x]["holm5"] = p
    return dict(protocol=fingerprint(), roles=seen, complete_family=complete)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories",nargs="+", type=Path)
    print(json.dumps(combine(cli.parse_args().directories), ensure_ascii=False, allow_nan=False, indent=2))
