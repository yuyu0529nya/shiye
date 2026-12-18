"""Read-only HTTP acceptance. Event tests only against a fresh, isolated QA instance."""
import argparse
import json
import sqlite3
import uuid
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler, HTTPCookieProcessor, Request

import numpy as np
from backend.online.sequence_experiment import SEQUENCE_EXPERIMENT, mild


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Unexpected redirect")


def browser():
    return build_opener(ProxyHandler({}), LocalOnly(), HTTPCookieProcessor(CookieJar()))


def ids(feed):
    return [v["note_idx"] for v in feed["items"]]


def main():
    if not __debug__:
        raise RuntimeError("Requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("release", type=Path)
    parser.add_argument("cold", type=int)
    parser.add_argument("--qa", type=Path, help="isolated event directory, never production")
    args = parser.parse_args()
    if args.qa and (args.port == 18080 or not (args.qa / "isolated-test").is_file()):
        raise ValueError("Refuse event probes outside isolated QA")
    base = f"http://127.0.0.1:{args.port}"
    data = dict(np.load(args.release, allow_pickle=False))
    row = int(np.flatnonzero(data["old"][:, 0] != data["new"][:, 0])[0])
    uid = int(data["users"][row])
    key = uuid.uuid4().hex

    def get(client, **kwargs):
        params = dict(scene="rec", user_idx=uid, ab=1, page=1, refresh_key=key)
        params.update(kwargs)
        with client.open(base + "/api/feed?" + urlencode(params), timeout=8) as r:
            body = json.load(r)
            assert body["ok"]
            if params["scene"] == "rec" and params["ab"]:
                assert "no-store" in r.headers["Cache-Control"]
            return body["feed"]

    for url in ("/", "/api/health", "/api/health?verbose=1"):
        with browser().open(base + url, timeout=10) as r:
            assert r.status == 200 and (len(r.read()) > 50 if url == "/" else json.load(r)["ok"])
    groups = {}
    for _ in range(60):
        b = browser()
        feed = get(b)
        exp = feed["experiment"]
        group = exp["assigned"]
        assert exp["name"] == SEQUENCE_EXPERIMENT and exp["served"] == group
        assert exp["status"] == ("control" if group == "control" else "applied")
        groups[group] = b, feed
        if len(groups) == 2:
            break
    assert len(groups) == 2
    a, first = groups["control"]
    b, second = groups["treatment"]
    for client, feed in groups.values():
        assert get(client)["experiment"] == feed["experiment"] and ids(get(client)) == ids(feed)
        assert len(feed["items"]) == 20 and feed["total"] == 100
        assert all(("experiment_token" in item) == (i < 10) for i, item in enumerate(feed["items"]))
        pages = [get(client, page=p) for p in range(2, 6)]
        assert all("experiment" not in page for page in pages)
        full = ids(feed) + sum(map(ids, pages), [])
        assert sorted(full) == sorted(data["old"][row].tolist())
        if client is a:
            assert full == data["old"][row].tolist()
        else:
            assert full[:2] == data["new"][row, :2].tolist()
        fresh = get(client, refresh_key=key+"2", exclude_note_ids=",".join(map(str, full[:20])))
        assert fresh["total"] == 80 and set(ids(fresh)).isdisjoint(full[:20])
        cold = get(client, user_idx=args.cold)
        assert cold["experiment"]["status"] == "no_history" and cold["items"]
    assert "experiment" not in get(a, ab=0)
    search = get(b, scene="search", query="咖啡")
    assert search["items"] and "experiment" not in search
    print("PASS HTTP health, sticky A/B, shared 100, first 2, 5 pages, exclusions, cold, opt-out, search")
    if not args.qa:
        return

    def post(client, token, kind):
        data = json.dumps([dict(token=token, kind=kind)]).encode()
        req = Request(base + "/api/experiment/events", data, {"Content-Type": "application/json"})
        with client.open(req, timeout=5) as response:
            assert json.load(response)["ok"]

    for client, feed in groups.values():
        token = feed["items"][2]["experiment_token"]
        for kind in ["impression", "impression", "click", "click"]:
            post(client, token, kind)
        try:
            post(b if client is a else a, token, "click")
        except HTTPError as e:
            assert e.code == 400
        else:
            raise AssertionError("Another browser can submit this token")
    with sqlite3.connect((args.qa/"events.sqlite3").resolve().as_uri()+"?mode=ro", uri=True) as db:
        totals = db.execute("""SELECT assigned, count(*), count(clicked_at) FROM impressions
            WHERE experiment=? AND request_id IN (?,?) GROUP BY assigned ORDER BY assigned""",
            (SEQUENCE_EXPERIMENT, first["request_id"], second["request_id"])).fetchall()
        assert totals == [("control", 1, 1), ("treatment", 1, 1)]
        counts = dict(db.execute("""SELECT note_idx, count(*) FROM impressions
            WHERE experiment=? AND served='treatment' GROUP BY note_idx""", (SEQUENCE_EXPERIMENT,)))
    assert ids(get(b)) == ids(second)
    before = ids(second)[2]
    expected = mild(data["new"][row].tolist(), data["utility"][row], data["topic"][row],
                    data["subtopic"][row], counts, {before})
    assert ids(get(b, refresh_key=key+"3")) == expected[:20]
    pause = args.qa / "pause-sequence"
    pause.touch(exist_ok=False)
    try:
        fallback = get(b)
        assert ids(fallback) == ids(first)
        assert fallback["experiment"] == dict(name=SEQUENCE_EXPERIMENT, assigned="treatment",
                                             served="control", status="sequence_paused")
    finally:
        pause.unlink()
    assert get(b)["experiment"]["served"] == "treatment"
    print("PASS QA attribution, deduplication, cross-browser rejection, exposure-aware refresh, pause/resume")


if __name__ == "__main__":
    main()
