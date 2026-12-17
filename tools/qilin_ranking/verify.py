"""Verify the published aggregate tables without model weights or GPU access."""

import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs/experiments/ranking-20261217"
METRICS = ("MRR@10", "MAP@10", "NDCG@10", "Recall@10")


def read_csv(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(a, b):
    check(isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10), f"{a} != {b}")


def key(row):
    return row["split"], row["scoring"], row["id"]


def main():
    scores = read_csv("scores")
    ix = {key(row): row for row in scores}
    check(len(ix) == len(scores) == 143, "Incomplete or duplicate scores")
    sizes = {"test": 11115, "audit19": 2675, "gap": 996, "evening": 6160}
    groups = {}
    for row in read_csv("groups"):
        groups.setdefault((row["split"], row["scoring"], row["model"]), {})[
            row["group"]
        ] = row
    for k, row in ix.items():
        count = int(row["requests"])
        check(count == sizes[k[0]], k)
        parts = groups[k]
        check(set(parts) == {"short", "long"}, k)
        check(sum(int(r["requests"]) for r in parts.values()) == count, k)
        for metric in METRICS:
            check(0 <= float(row[metric]) <= 1, k)
            close(
                sum(float(r[metric]) * int(r["requests"]) for r in parts.values())
                / count,
                row[metric],
            )
    pairs = read_csv("pairs")
    for row in pairs:
        k = row["split"], row["scoring"]
        metric = row["metric"]
        a = float(ix[(*k, row["model"])][metric])
        b = float(ix[(*k, row["reference"])][metric])
        close(a - b, row["difference"])
        close((a - b) / b, row["relative_fraction"])
        check(sum(int(row[v]) for v in ("wins", "losses", "ties")) == sizes[k[0]], row)
        check(float(row["low95"]) <= float(row["high95"]), row)
    check(len(pairs) == 1502, "Incomplete comparisons")
    folds = load("splits")
    check(len(folds) == 4 and sum(f["scored"] for f in folds) == 47259, "Fold coverage")
    check(sum(f["pairs"] for f in folds) == 684007, "Exposure coverage")
    for f in folds:
        check(f["fit_end"] < f["start"] - 60 and not f["session_overlap"], f)
    for row in read_csv("teachers"):
        f = folds[int(row["fold"])]
        check(
            (int(row["train_requests"]), int(row["scored_requests"]))
            == (f["fit"], f["scored"]),
            row,
        )
    for m, v in load("mined").items():
        check(v["pairs"] == load("check")["pairs"][m][2] == 338622, m)
    r = load("routing")
    diff = r["shared_minus_direct"]
    for i, metric in enumerate(r["metrics"]):
        for mode in ("direct", "shared"):
            close(r[mode][i], ix["test", mode, "previous"][metric])
        close(r["shared"][i] - r["direct"][i], diff["delta"][i])
        check(
            sum(diff[q][i] for q in ("wins", "losses", "ties"))
            == r["requests"]
            == 11115,
            metric,
        )
    check(
        max(r["direct"][0], r["shared"][0]) <= r["oracle_mrr10"] <= 1, "Oracle bounds"
    )
    print(
        f"Verified {len(scores)} scores, {len(pairs)} paired comparisons, {len(folds)} temporal folds."
    )
    for model in ["previous", "kd", "both", "both_random", "blend", "dcn132", "w_dien"]:
        row = ix["test", "direct", model]
        print(model, *(f"{float(row[m]):.5f}" for m in METRICS[:2]))


if __name__ == "__main__":
    main()
