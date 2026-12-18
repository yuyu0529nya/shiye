"""Extract numeric fields only from supplementary server reports."""
import csv
import json
import os
from pathlib import Path


def load(key, file):
    return json.loads((Path(os.environ[key]) / file).read_text())


def rows(key, file):
    with (Path(os.environ[key]) / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def basic(row):
    return {k: float(row[k]) for k in ("MRR@10", "MAP@10", "NDCG@10", "Recall@10")}


def replay(row):
    assert int(row["requests"]) == 12313
    if "hit_requests" in row:
        row = dict(row, users_hit_requests=row["hit_requests"])
    fields = ("requests", "users_hit_requests", "distinct10", "hits10", "hits100")
    scores = ("hit10", "recall10", "recall100", "mrr10", "ndcg10", "map10")
    return {**{k: int(row[k]) for k in fields}, **{k: float(row[k]) for k in scores}}


def main():
    models = {"BERT", "control", "hard", "multi", "both", "w_lgb", "w_xgb", "w_dien", "deep"}
    initial = {r["方案"]: basic(r) for r in rows("BENCHMARK", "scores.csv")
               if r["范围"] == "test" and r["场景"] == "推荐" and r["方案"] in models}
    assert set(initial) == models
    joint = {r["config"]: basic(r) for r in rows("JOINT_RANK", "scores.csv")
             if r["stage"] == "primary" and r["config"].startswith("plain_")}
    assert initial["control"] == joint["plain_control"]
    arms = {**load("COGEN", "results.json")["arms"], **load("COGEN", "bridge.json")["arms"]}
    retrieval = {}
    for k, v in load("COGEN", "retrieval.json").items():
        n = sum(h["n"] for h in v["hours"].values())
        assert n == 12268 and sum(h["hits"] for h in v["hours"].values()) == v["hits"]
        retrieval[k] = dict(requests=n, hits=v["hits"], recall=v["recall"])
    data = dict(initial=initial, joint_rank=joint, retrieval300=retrieval,
                original={k: replay(v) for k, v in load("E2E", "results.json")["arms"].items()},
                cogen={k: replay(v["metrics"]) for k, v in arms.items()},
                joint_flow={r["arm"]: replay(r) for r in rows("JOINT_FLOW", "summary.csv")})
    assert data["original"]["rerank"] == data["joint_flow"]["rerank"]
    Path("stages.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
