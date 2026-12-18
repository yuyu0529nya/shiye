"""Build or verify the scorecard from public aggregates, using stdlib only."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs/experiments"
DEST = ROOT / "acceptance/scorecard.csv"
FIELDS = ("MRR@10", "MAP@10", "NDCG@10", "Recall@10", "Hit@10", "Recall@100", "Recall@300")


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def eq(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Mismatch: {x} vs {y}")


def build():
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["protocol", "requests", "model", *FIELDS, "hit_requests", "distinct10", "archive"])

    def add(protocol, n, name, d, source):
        values = []
        for k in FIELDS:
            v = d.get(k, d.get(k.lower().replace("@", "")))
            if v is not None and not 0 <= float(v) <= 1:
                raise ValueError((protocol, name, k))
            values.append("" if v is None else f"{float(v):.9f}")
        if "users_hit_requests" in d:
            eq(float(d["hit10"]) * n, d["users_hit_requests"])
        if not (ROOT / source).is_file():
            raise FileNotFoundError(source)
        writer.writerow([protocol, n, name, *values, d.get("users_hit_requests", ""),
                         d.get("distinct10", ""), source])

    group = "benchmarks/qilin-next-round.json"
    archive = load(group[:-5])
    search = archive["search_fixed_candidates"]
    add("search_rank", 6192, "char_bm25", load("benchmarks/search-reranking")["bm25"],
        "benchmarks/search-reranking.json")
    add("search_rank", 6192, "image_text", search["dcn"]["comparisons"]["full"]["before"], group)
    for name in ("dcn", "dcn-static", "dcn-rolling"):
        add("search_rank", 6192, name, search[name]["comparisons"]["full"]["after"], group)
    title = load("benchmarks/search-title-public")
    add("search_catalog", title["requests"], "lexical",
        load("benchmarks/catalog-retrieval")["search"]["public"]["baseline"],
        "benchmarks/catalog-retrieval.json")
    add("search_catalog", title["requests"], "fusion_title",
        title["options"][title["selected"]]["metrics"], "benchmarks/search-title-public.json")
    rec = archive["recommendation_recall_admission"]["test_replays"]["public"]["all"]
    for name in ("before", "after"):
        add("rec_catalog", rec["requests"], name, {"Recall@100": rec[name]}, group)
    hours = load("adaptive-ranking/recall-stages")["groups"]
    for key in ("all", "19", "20", "21"):
        for stage, d in hours[key]["stages"].items():
            add("rec_window_" + key, hours[key]["requests"], stage,
                {"Recall@100": d["macro"]}, "adaptive-ranking/recall-stages.json")

    stages = load("acceptance/stages")
    for stage, arms in stages.items():
        for name, d in arms.items():
            n = d.get("requests", 11115)
            if stage == "retrieval300":
                d = {"Recall@300": d["recall"]}
            add("rec_" + stage, n, name, d, "acceptance/stages.json")
    for metric in FIELDS[:4]:
        eq(stages["initial"]["control"][metric], stages["joint_rank"]["plain_control"][metric])
    eq(stages["joint_flow"]["sort-seq"]["recall100"], hours["all"]["stages"]["balanced"]["macro"])
    eq(stages["original"]["rerank"]["users_hit_requests"],
       stages["joint_flow"]["rerank"]["users_hit_requests"])
    ext = load("acceptance/external")
    for row in rows("ranking-20261217/scores.csv"):
        if row["split"] == "test" and row["scoring"] == "direct":
            if row["id"] in ext["means"]:
                eq(row["requests"], ext["requests"])
                eq(row["users"], ext["users"])
                for field in FIELDS[:4]:
                    eq(row[field], ext["means"][row["id"]][field])
            add("rec_rank", int(row["requests"]), row["id"], row, "ranking-20261217/scores.csv")
        else:
            add("rec_rank_" + row["split"] + "_" + row["scoring"], int(row["requests"]),
                row["id"], row, "ranking-20261217/scores.csv")
    for key, diffs in ext["comparisons"].items():
        a, b = (ext["means"][k] for k in key.split("-"))
        for field, row in diffs.items():
            eq(a[field] - b[field], row["delta"])
            eq(a[field] / b[field] - 1, row["relative"])
            eq(row["wins"] + row["losses"] + row["ties"], ext["requests"])
    q = load("benchmarks/qwen4-attention")
    for name, row in q["results"].items():
        add("rec_bert_top10", q["requests"], name, row["metrics"], "benchmarks/qwen4-attention.json")
    route = load("adaptive-ranking/summary")
    for name, v in route["means"].items():
        add("rec_routing", route["n"], name, dict(zip(FIELDS[:2], v)), "adaptive-ranking/summary.json")
    for row in rows("sequence-ab/summary.csv"):
        if row["split"] == "public-exact":
            add("rec_sequence", int(row["requests"]), row["policy"], row, "sequence-ab/summary.csv")

    ab = load("acceptance/ablation")
    combined = ab["combined"]["arms"]
    for name, d in combined.items():
        for field in ("requests", "users_hit_requests", "hits10", "hits100"):
            eq(d[field], sum(ab[k]["arms"][name][field] for k in ("early", "later")))
        for field in ("hit10", "recall100", "ndcg10", "mrr10", "map10", "recall10"):
            eq(d[field] * d["requests"], sum(ab[k]["arms"][name][field] *
                                             ab[k]["arms"][name]["requests"] for k in ("early", "later")))
        add("rec_replay", d["requests"], "ablation_" + name, d, "acceptance/ablation.json")
    for key, change in ab["combined"]["changes"].items():
        a, b = (combined[k] for k in key.split("-"))
        eq(change["gained"] - change["lost"], change["net"])
        eq(change["net"], a["users_hit_requests"] - b["users_hit_requests"])
        eq(change["hit10_delta_95"][0], a["hit10"] - b["hit10"])
    for source, original, arm in (("adaptive-pool", "reference", "reference"),
                                  ("hard-rank", "random", "111"),
                                  ("interest-sequence", "baseline", "111")):
        data = load(source + "/results")
        public = data.get("windows", data)["public"]
        for name, d in public["arms"].items():
            add("rec_replay", public["requests"], source + "_" + name, d, source + "/results.json")
        for field, value in combined[arm].items():
            eq(value, public["arms"][original][field])
    pool = load("adaptive-pool/results")["public"]["pool"]
    eq(pool["dynamic"]["hits"] - pool["fixed"]["hits"], pool["dynamic_vs_fixed"]["net"])
    for run in ("bench", "bench-repeat"):
        bench = load("acceptance/" + run)
        for key, num in (("base", 4), ("exposure", 5), ("full", 7)):
            row = bench[key]
            eq(row["model_bytes"], sum(list(bench["models"].values())[:num]))
            if not 0 < row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]:
                raise ValueError(key)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = build()
    if args.write:
        DEST.write_text(output, encoding="utf-8")
    if DEST.read_text(encoding="utf-8") != output:
        raise ValueError("Scorecard differs from verified archives")
    print("Verified", len(output.splitlines()) - 1, "rows")
