"""Check published aggregates, uncertainty intervals and generated charts. Standard library only."""
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from chart import DOCS, RESULT, ARMS, figure

ROOT = DOCS / "experiments/sequence-ab"
REF = Path(__file__).resolve().parent / "reference"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def check(condition, field):
    if not condition:
        raise ValueError(field)


def main():
    with (ROOT/"summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(row["split"], row["policy"]): row for row in rows}
    check(len(index) == len(rows) == 42, "split count")
    for split in ("public-exact", "dec-exact", "tune-exact"):
        run = read(split)
        common = run["arms"]["old"]
        for name, values in run["arms"].items():
            row = index[split, name]
            for k in set(row).intersection(values):
                check(math.isclose(float(row[k]), values[k]), (split, name, k))
            check(values["recall100"] == common["recall100"], "same recall")
            check(values["hits100"] == common["hits100"], "same click count")
            check(math.isclose(values["hit10"] * run["requests"], values["users_hit_requests"]), "hit")
            check(0 <= values["users_hit_requests"] <= values["hits10"] <= run["clicks"], "clicks")
    check(RESULT["warm_hits"] == [6259, 2711, 1612], "funnel")
    check(RESULT["warm"] == 6137 and RESULT["requests"] == 6167, "fallback")
    audit = read("verification")["public-exact"]
    check(audit["passed"] and audit["clicks"] == RESULT["clicks"], "crosscheck")
    for name, metrics in audit["paired"].items():
        a, b = name.split(" vs ")
        for field, (delta, lo, hi) in metrics.items():
            check(math.isclose(ARMS[a][field]-ARMS[b][field], delta, abs_tol=1e-12), field)
            check(lo <= delta <= hi, (name, field))
    choice = read("selection")
    check(len(choice["grid"]) == 40, "selection grid")
    check(read("evaluation")["strategies"]["mild"] == [.05, .08, .325, 2], "policy")
    for name in ("score.py", "learn.py", "calibrate.py", "policy.py", "diverse.cpp"):
        # The frozen calibrator file included one extra blank line at EOF.
        raw = (REF/name).read_bytes() + (b"\n" if name == "calibrate.py" else b"")
        check(hashlib.sha256(raw).hexdigest() == choice["sha"][name], name)
    for mobile, suffix in ((True, "-mobile"), (False, "")):
        svg = (DOCS / f"images/sequence-ab{suffix}.svg").read_text()
        ET.fromstring(svg)
        check(svg == figure(mobile), "regenerate chart.py")
    print("PASS 42 rows, fixed recall, paired intervals, source hashes, figures")
    for metric in ("hit10", "ndcg10", "distinct", "repeat"):
        print(metric, {k: ARMS[k][metric] for k in ("old", "new", "mild")})


if __name__ == "__main__":
    main()
