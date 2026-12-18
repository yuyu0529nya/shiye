"""Replay fixed slates, toggling score terms without refitting or renormalizing."""
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import log_expit

from policy_fit import load, centered, utility
from decision import front
from lock_policy import page
from metrics import score, summary, paired, check
from pool_inputs import P
from verify import ground_truth, delta

HARD = Path(os.environ["HARD"]).resolve()


def read(name):
    cwd = Path.cwd()
    try:
        os.chdir(HARD)
        return load(name)
    finally:
        os.chdir(cwd)


def replay(name):
    d = read(name)
    z = dict(np.load(HARD / (name + "-pred.npz")))
    u, t, warm = (z[k] for k in ("u", "t", "warm"))
    assert np.array_equal(u[warm], d["u"]) and np.array_equal(t[warm], d["t"])
    check(d["ids"], 210)
    click = centered(log_expit(d["signal_ctr"]))
    pair = centered(d["signal_random"])
    pair *= click.std(1, keepdims=True) / pair.std(1, keepdims=True).clip(min=.05)
    exp = centered(d["exposure"] - d["base"])
    previous = np.load(Path(os.environ['ADAPT']) / (name + '-predictions.npz'))
    for key in ('u', 't', 'warm'):
        np.testing.assert_array_equal(z[key], previous[key])
    pred = {'reference': previous['reference']}

    def save(key, a):
        out = z["baseline"].copy()
        out[warm] = a
        check(out, 100)
        pred[key] = out

    for e, c, r in product(range(2), repeat=3):
        v = d["base"] + .25 * e * exp + .60 * (.45 * c * click + .55 * r * pair)
        out, top = page(d, dict(d, request=v), [0, 0, 1, 0])
        save(f"{e}{c}{r}", out)
        if e and c and r:
            np.testing.assert_array_equal(v, utility(d, "random", .25, .60))
            save("no_probe", top)
            save("raw", front(d["ids"], v)[0])
    for key, saved in [("000", "baseline"), ("111", "random")]:
        np.testing.assert_array_equal(pred[key], z[saved])

    labels = ground_truth(P.resolve(), int(t.min()), int(t.max()) + 1)
    assert len(set(zip(u, t))) == len(labels) == len(t)
    y = np.full((len(t), 128), -1, "i")
    for i, key in enumerate(zip(u, t)):
        clicked = sorted(labels[key][2])
        y[i, :len(clicked)] = clicked
    return dict(u=u, y=y, **pred)


def analyze(data, intervals=False):
    u, y = data["u"], data["y"]
    scores = {k: score(a, y) for k, a in data.items() if k not in ("u", "y")}
    arms = {k: summary(s, data[k]) for k, s in scores.items()}
    comparisons = [("111", k) for k in ("reference", "raw", "000", "011", "101", "110", "100", "no_probe")]
    comparisons += [("no_probe", "raw"), ("100", "000")]
    diffs, changes = {}, {}
    for new, ref in comparisons:
        key = new + "-" + ref
        a, b = scores[new], scores[ref]
        changes[key] = delta(a[:, 1] > 0, b[:, 1] > 0)
        diffs[key] = a[:, 1] - b[:, 1]
    if intervals:
        x = np.column_stack(list(diffs.values()))
        for k, ci in paired(u, x, np.zeros_like(x), fields=list(diffs)).items():
            changes[k]["hit10_delta_95"] = ci
        for base in ("reference", "000"):
            changes["111-" + base]["paired_metrics"] = paired(u, scores["111"], scores[base])
    return dict(users=len(np.unique(u)), arms=arms, changes=changes)


if __name__ == "__main__":
    folds = {k: replay(k) for k in ("early", "later")}
    merged = {k: np.concatenate([fold[k] for fold in folds.values()]) for k in folds["early"]}
    assert len(merged["u"]) == 10942
    report = {k: analyze(d) for k, d in folds.items()}
    report["combined"] = analyze(merged, True)
    Path("ablation.json").write_text(json.dumps(report, indent=2) + "\n")
