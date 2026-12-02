"""Bounded competition between twenty incumbent and twenty new recommendation notes."""

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np


DEPTH = 20
FEATURES = ("new_route", "old_rank", "new_rank", "sequence_similarity", "best_text_similarity",
            "latest_text_similarity", "hourly_click_users")


def tail_model(info, root):
    url = urlparse(info["endpoint"])
    if (url.scheme, url.hostname, url.path) != ("http", "127.0.0.1", "/tail-features") or any(
            (url.username, url.password, url.query, url.fragment)):
        raise ValueError("Expected a loopback tail feature service")
    reports = []
    for split in ("validation", "holdout"):
        raw = (Path(root) / info[split]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info[split+"_sha256"]:
            raise ValueError("Tail competition evaluation fingerprint changed")
        report = json.loads(raw)
        if (report["split"] != split or report["selected"] == "current"
                or report["options"][report["selected"]]["paired"]["ci95"][0] <= 0):
            raise ValueError("Tail competition needs confirmed improvement in both periods")
        reports.append(report)
    val, late = reports
    weights = np.asarray(val["fit"]["weights"], dtype=np.float64)
    if (late["frozen_validation"]["sha256"] != info["validation_sha256"] or late["fit"] != val["fit"]
            or late["selected"] != val["selected"] or val["fit"]["features"] != list(FEATURES)
            or weights.shape != (len(FEATURES),) or not np.isfinite(weights).all()):
        raise ValueError("Tail competition differs from its frozen scorer")
    budget, margin = val["selected"].split("/")
    if int(budget) not in (1,3,10) or float(margin) not in (0., .5, 1.):
        raise ValueError("Unexpected tail competition policy")
    return info["endpoint"], weights, int(budget), float(margin)


def request_tail_features(endpoint, manifest, history, incumbents, excluded):
    data = {"manifest_sha256": manifest, "history": history, "incumbents": incumbents, "excluded": excluded}
    req = Request(endpoint, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=.8) as response:
        answer = json.loads(response.read(16385))
    if not isinstance(answer, dict):
        raise ValueError("Expected a tail feature response object")
    new = answer.get("ids")
    if (answer.get("manifest_sha256") != manifest or not isinstance(new, list) or len(new) != DEPTH
            or any(type(n) is not int or n < 0 for n in new) or len(set(new)) != DEPTH
            or set(new).intersection(history) or set(new).intersection(incumbents) or set(new).intersection(excluded)):
        raise ValueError("Invalid sequence competition response")
    try:
        sim = np.asarray(answer.get("similarities"), dtype=np.float32)
    except (TypeError, OverflowError) as error:
        raise ValueError("Malformed candidate similarities") from error
    if sim.shape != (2*DEPTH, 3) or not np.isfinite(sim).all():
        raise ValueError("Invalid candidate similarities")
    return new, sim


def tail_scores(incumbents, new, sim, counts, weights):
    source = np.repeat([0, 1], DEPTH)
    pos = -np.log(np.tile(np.arange(1, DEPTH+1), 2))
    popularity = np.log1p([counts.get(n,0) for n in incumbents[-DEPTH:] + new])
    features = np.column_stack((source, pos*(1-source), pos*source, sim, popularity)).astype(np.float32)
    return features @ weights


def select_swaps(scores, budget, margin):
    old = np.argsort(scores[:DEPTH], kind="stable")[:budget]
    new = np.argsort(-scores[DEPTH:], kind="stable")[:budget]
    return [(int(i), int(j)) for i,j in zip(old, new, strict=True) if scores[DEPTH+j] > scores[i] + margin]


def apply_tail_swaps(candidates, notes, scores, swaps):
    if not swaps:
        return candidates, {}
    head = candidates[:100]
    displaced, ranks = [], {}
    for i,j in swaps:
        slot = 100 - DEPTH + i
        displaced.append(head[slot])
        note = notes[j]
        head[slot] = (note, float(scores[DEPTH+j]), "阅读兴趣精排补充")
        ranks[note] = j+1
    tail = [row for row in candidates[100:] if row[0] not in ranks]
    return (head + displaced + tail)[:len(candidates)], ranks
