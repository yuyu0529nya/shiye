"""Check the published aggregates using only Python's standard library."""

import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs" / "experiments" / "adaptive-ranking"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(actual, expected):
    require(isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), (actual, expected))


def quality(summary):
    groups = [load(f"quality-{k}") for k in summary["blocks"]]
    n = summary["n"]
    require(n == sum(summary["blocks"].values()) == 18820, "unexpected sample")
    for part, size in zip(groups, summary["blocks"].values()):
        require(part["n"] == size, "cohort size")
    for model, scores in summary["means"].items():
        for i, score in enumerate(scores):
            total = sum(part["n"] * part["means"][model][i] for part in groups)
            close(score, total / n)
    for contrast, result in summary["paired"].items():
        a, b = contrast.split(" vs ")
        for i in range(2):
            delta = summary["means"][a][i] - summary["means"][b][i]
            close(delta, result["delta"][i])
            close(delta / summary["means"][b][i], result["relative"][i])
            require(sum(result[k][i] for k in ("wins", "losses", "ties")) == n, contrast)
    for name, values in summary["usage"].items():
        for k, value in zip(("calls", "won", "lost"), values):
            require(sum(part["usage"][name][k] for part in groups) == value, name)
        calls, won, lost = values
        require(0 <= won + lost <= calls <= n, name)
        # Swapping positions 1 and 2 changes RR by exactly half or zero.
        ref = "light" if name == "gated" else "base"
        close((won - lost) / (2 * n), summary["paired"][f"{name} vs {ref}"]["delta"][0])
    calls, won, lost = summary["usage"]["dual"]
    print(f"{n:,} requests | calls {calls / n:.2%} | first hit +{won} / -{lost}")


def latency(summary):
    for name in ("early-dual", "cross-dual"):
        t = load(name + "-timing")
        check = summary["timing"][name]
        require(t["same_device"] and t["n"] == 384, name)
        require(t["normal_diff"] == t["stress_diff"] == 0, "offline / replay mismatch")
        close(t["saved"], 1 - t["work"] / t["before"])
        for count in (11115, 14565):
            saved = 1 - (t["work"] + 1000 * t["prep"] / count) / t["before"]
            close(t[f"save{count}"], saved)
        close(t["save14565"], check["save"])
        for key, field in [("stress_n", "n"), ("p95", "p95"), ("over", "over")]:
            close(check[key], t["stress"][field])
        print(f"{name} | amortized savings {check['save']:.1%} | "
              f"triggered stress P95 {check['p95']:.1f} ms, n={check['stress_n']}")


def recall_stages(reference):
    data = load("recall-stages")
    for key in ("period", "budget"):
        require(data[key] == reference[key], key)
    groups = data["groups"]
    overall = groups["all"]
    order = ("baseline", "activity", "admission", "balanced")

    def check_steps(rows, names):
        for before, after in zip(names, names[1:]):
            a, b = rows[before], rows[after]
            close(b["macro"] - a["macro"], b["delta"])
            require(b["hits"] - a["hits"] == b["gained"] - b["lost"], after)

    for group in groups.values():
        check_steps(group["stages"], order)
    for key, rows in data["pool"].items():
        check_steps(rows, order[:3])
        for stage in ("activity", "admission"):
            counted = sum(rows[stage][k] for k in ("wins", "losses", "ties"))
            require(counted == groups[key]["active"], (key, stage))
    for key, ref in reference["groups"].items():
        group = groups[key]
        require(group["requests"] == ref["requests"] and group["active"] == ref["warm"], key)
        for stage, name in (("admission", "previous"), ("balanced", "frozen")):
            for metric in ("hits", "macro"):
                close(group["stages"][stage][metric], ref["rank"][name][metric])

    hours = ("19", "20", "21")
    for keys in (hours, ("low", "medium", "high")):
        parts = [groups[k] for k in keys]
        for field in ("requests", "active", "clicks"):
            require(sum(p[field] for p in parts) == overall[field], field)
        for stage, row in overall["stages"].items():
            for field in ("hits", "gained", "lost"):
                if field in row:
                    require(sum(p["stages"][stage][field] for p in parts) == row[field], (stage, field))
            total = sum(p["requests"] * p["stages"][stage]["macro"] for p in parts)
            close(total / overall["requests"], row["macro"])

    contrasts = data["contrasts"]
    new = data["pool"]["medium"]["admission"]["gained"]
    require(new == contrasts["new_medium"], "medium entrants")
    missed = new - contrasts["frozen_medium"]["kept_new"]
    best = max(hours, key=lambda k: groups[k]["stages"]["balanced"]["macro"])
    peak = groups[best]["stages"]["balanced"]["macro"]
    start, end = (overall["stages"][key] for key in ("baseline", "balanced"))
    print(f"Recall@100 {start['macro']:.4%} -> {end['macro']:.4%} | {best}h {peak:.4%} | "
          f"relative {end['macro'] / start['macro'] - 1:+.2%} | hits {end['hits'] - start['hits']:+d} | "
          f"medium entrants missed {missed}/{new}")


def recall():
    data = load("recall")
    groups = data["groups"]
    overall = groups["all"]
    parts = [groups[k] for k in ("19", "20", "21")]
    require(data["budget"]["output"] == 100, "recall cutoff")
    for key in ("requests", "warm", "clicks"):
        require(sum(p[key] for p in parts) == overall[key], key)
    for name, result in overall["rank"].items():
        hits = sum(p["rank"][name]["hits"] for p in parts)
        require(hits == result["hits"], name)
        total = sum(p["requests"] * p["rank"][name]["macro"] for p in parts)
        close(total / overall["requests"], result["macro"])
        if name != "frozen":
            ref = overall["rank"]["frozen"]
            close(result["macro"] - ref["macro"], result["delta"])
            require(result["gained"] - result["lost"] == hits - ref["hits"], name)
    recall_stages(data)


if __name__ == "__main__":
    report = load("summary")
    quality(report)
    latency(report)
    recall()
