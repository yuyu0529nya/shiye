"""Recalculate the published holdout scores from anonymous, grouped hit counts."""

import argparse
import csv
import json
from fractions import Fraction
from math import isclose
from pathlib import Path


def recalculate(folder):
    models = ("stable", "recent", "interleaved", "fused", "bounded")
    totals = {name: [0, Fraction(0), Fraction(0)] for name in models}
    requests = 0
    with (folder / "position-counts.tsv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            n, positives = int(row["requests"]), int(row["positive_notes"])
            if min(n, positives) < 1:
                raise ValueError("Each group needs requests with observed clicks")
            requests += n
            for name in models:
                hits, first = int(row[name + "_hits"]), int(row[name + "_first_click_in_ten"])
                if not 0 <= hits <= min(100, positives) or not 0 <= first <= 10 or (first and not hits):
                    raise ValueError("Inconsistent hit counts")
                if name in ("fused", "bounded") and first != int(row["stable_first_click_in_ten"]):
                    raise ValueError("Protected first page changed")
                totals[name][0] += n * hits
                totals[name][1] += Fraction(n * hits, positives)
                if first:
                    totals[name][2] += Fraction(n, first)
    primary = json.loads((folder / "ranking-results.json").read_bytes())["splits"]["holdout"]
    tail = json.loads((folder / "tail-results.json").read_bytes())["splits"]["holdout"]
    if requests != primary["requests"] or requests != tail["requests"]:
        raise ValueError("The request counts differ")
    for name, (hits, recall, mrr) in totals.items():
        expected = tail if name == "bounded" else primary["models"][name]
        recall, mrr = float(recall / requests), float(mrr / requests)
        if (hits != expected["hits_at_100"] or not isclose(recall, expected["recall_at_100"], abs_tol=1e-12)
                or not isclose(mrr, expected["mrr_at_10"], abs_tol=1e-12)):
            raise ValueError(f"Different scores for {name}")
        print(f"{name:12} {requests:6d} requests  {hits:4d} hits  Recall@100 {recall:.6%}  MRR@10 {mrr:.7f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("docs/experiments"))
    recalculate(parser.parse_args().folder)
