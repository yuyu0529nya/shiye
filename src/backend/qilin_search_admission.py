"""Shared tail-admission policy for Qilin search serving and replay."""

import base64
import json
from urllib.request import Request, urlopen

import numpy as np

from backend.qilin_rank_features import normalize


ADMISSION_LIMIT = 3
ADMISSION_TAIL = 5
ADMISSION_ROUTE_DEPTH = 100
CONTEXT_ANCHORS = 3
CONTEXT_HEAD = 30
ADMISSION_VECTOR_WIDTH = 512
ADMISSION_VECTOR_BYTES = ADMISSION_VECTOR_WIDTH * 4
ADMISSION_WIRE_LENGTH = 4 * ((ADMISSION_VECTOR_BYTES + 2) // 3)


def remote_neighbors(endpoint, vector, index_sha256, index_ids):
    encoded = base64.b64encode(vector.astype("<f4", copy=False).tobytes()).decode("ascii")
    data = json.dumps({"vector": encoded, "index_sha256": index_sha256}).encode()
    request = Request(endpoint, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=0.05) as response:
        record = json.loads(response.read(8193))
    ids = record["ids"]
    if (record["index_sha256"] != index_sha256 or not isinstance(ids, list)
            or len(ids) != min(len(index_ids), ADMISSION_ROUTE_DEPTH)
            or any(type(note) is not int or not 0 <= note <= int(index_ids[-1]) for note in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Search retrieval returned IDs outside the verified index")
    positions = np.searchsorted(index_ids, ids)
    if not np.array_equal(index_ids[positions], ids):
        raise ValueError("Search retrieval returned IDs outside the verified index")
    return ids


def remote_cover_neighbors(endpoint, query, vector, manifest_sha256, notes, catalog_ids):
    encoded = base64.b64encode(vector.astype("<f4", copy=False).tobytes()).decode("ascii")
    data = json.dumps({"query": query, "vector": encoded, "manifest_sha256": manifest_sha256}, ensure_ascii=False).encode()
    request = Request(endpoint, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=0.35) as response:
        record = json.loads(response.read(8193))
    ids = record["ids"]
    if (record["manifest_sha256"] != manifest_sha256 or not isinstance(ids, list)
            or len(ids) != min(notes, ADMISSION_ROUTE_DEPTH) or any(type(note) is not int for note in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Cover fusion returned an invalid candidate list")
    positions = np.searchsorted(catalog_ids, ids)
    if (positions >= len(catalog_ids)).any() or not np.array_equal(catalog_ids[positions], ids):
        raise ValueError("Cover fusion returned IDs outside the serving catalog")
    return tuple(ids)


def novel_candidates(order, route):
    existing = set(order)
    return [note for note in route if note not in existing][:ADMISSION_LIMIT]


def admission_group(order, proposed, protected):
    return list(dict.fromkeys(order[max(protected, len(order) - ADMISSION_TAIL):] + proposed))


def combined_admission_group(order, cover, title, protected):
    # A note displaced by the cover step already has a score from its original tail position.
    incoming_title = novel_candidates(order + cover, title)
    return admission_group(order, cover + incoming_title, protected)


def competitive_candidates(proposed, scores):
    return sorted(proposed, key=lambda note: -scores[note])[:ADMISSION_LIMIT]


def title_context(ids, vectors, notes, titles, query, vector, *, stable_head=False):
    key = normalize(query)
    if len(key) < 2:
        return None
    depth = CONTEXT_HEAD if stable_head else CONTEXT_ANCHORS
    matched = np.asarray([note for note in notes[:depth] if key in normalize(titles[note] or "")], dtype=ids.dtype)
    if not len(matched):
        return None
    offsets = np.searchsorted(ids, matched)
    if (offsets >= len(ids)).any() or not np.array_equal(ids[offsets], matched):
        raise ValueError("A search title anchor is outside the active catalog")
    members = vectors[offsets].astype(np.float32)
    if stable_head:
        selected = np.lexsort((matched, -(members @ vector)))[:CONTEXT_ANCHORS]
        members = members[selected]
    centroid = members.mean(axis=0)
    size = np.linalg.norm(centroid)
    return centroid / size if size else None


def admit(order, route, scores, margin, protected):
    if len(order) <= protected or not scores:
        return order
    tail = order[max(protected, len(order) - ADMISSION_TAIL):]
    weakest = sorted(tail, key=lambda note: scores[note])
    proposed = sorted(novel_candidates(order, route), key=lambda note: -scores[note])
    accepted = [(old, note) for old, note in zip(weakest, proposed) if scores[note] > scores[old] + margin]
    removed = {old for old, _ in accepted}
    return [note for note in order if note not in removed] + [note for _, note in accepted]


def apply_to_result_list(candidates, order, changed, scores):
    """Apply the top-100 membership change and keep later pages unique."""
    if order == changed:
        return candidates
    rows = {row[0]: row for row in candidates}
    head = [rows[note] if note in rows else (note, scores[note], "") for note in changed]
    first = set(changed)
    tail = [row for row in candidates[len(order):] if row[0] not in first]
    # A note lifted from a later page vacates a slot for a displaced incumbent.
    vacancy = len(candidates) - len(head) - len(tail)
    displaced = [rows[note] for note in order if note not in first]
    return head + displaced[:vacancy] + tail
