"""Read-only live report. Count browsers, not profile IDs. Never infer CTR for empty arms."""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
import sqlite3

NAME = "rec-sequence-mild-v1"


def report(path):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        assigned = db.execute("""
            WITH arms(assigned) AS (VALUES ('control'), ('treatment'))
            SELECT assigned, COUNT(DISTINCT visitor) AS browsers, COUNT(note_idx) AS impressions,
                   COUNT(clicked_at) AS clicks, 1.0*COUNT(clicked_at)/NULLIF(COUNT(note_idx),0) AS ctr,
                   COUNT(DISTINCT note_idx) AS notes
            FROM arms LEFT JOIN (SELECT * FROM impressions WHERE experiment=?) USING (assigned)
            GROUP BY assigned ORDER BY assigned
        """, (NAME,)).fetchall()
        breakdown = db.execute("""
            SELECT assigned, served, status, COUNT(*) AS impressions, COUNT(clicked_at) AS clicks
            FROM impressions WHERE experiment=? GROUP BY assigned, served, status
            ORDER BY assigned, served, status
        """, (NAME,)).fetchall()
    a, b = (r["ctr"] for r in assigned)
    return {"experiment": NAME, "arms": list(map(dict, assigned)),
            "delta_pp": None if a is None or b is None else 100*(b-a),
            "breakdown": list(map(dict, breakdown))}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("database", type=Path)
    print(json.dumps(report(parser.parse_args().database), indent=2))
