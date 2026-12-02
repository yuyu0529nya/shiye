"""Loopback protocol for the learned recommendation retrieval service."""

import json
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np

from backend.qilin_topic_recommendation import EXTRA_DEPTH


HISTORY_LIMIT = 20
EXCLUSION_LIMIT = 8192


def sequence_endpoint(endpoint):
    url = urlparse(endpoint)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.username is not None
            or url.path != "/recommend" or url.query or url.fragment):
        raise ValueError("Sequence recommendation requires a loopback recommendation endpoint")
    return url


def sequence_candidates(endpoint, manifest, history, excluded, catalog, *, limit=EXTRA_DEPTH):
    if len(history) > HISTORY_LIMIT or len(excluded) > EXCLUSION_LIMIT:
        raise ValueError("Sequence recommendation inputs exceed the evaluated service limits")
    if limit not in (EXTRA_DEPTH, 60):
        raise ValueError("Unsupported recommendation depth")
    payload = {"manifest_sha256": manifest, "history": history, "excluded": excluded}
    if limit != EXTRA_DEPTH:
        payload["limit"] = limit
    body = json.dumps(payload, separators=(",", ":"))
    request = Request(endpoint, data=body.encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=.35) as response:
        record = json.loads(response.read(4097))
    ids = record.get("ids") if isinstance(record, dict) else None
    if (not isinstance(ids, list) or len(ids) > limit or any(type(note) is not int or note < 0 for note in ids)
            or len(set(ids)) != len(ids) or record.get("manifest_sha256") != manifest):
        raise ValueError("Sequence recommendation returned an invalid route")
    offsets = np.searchsorted(catalog, ids)
    if ((offsets >= len(catalog)).any() or not np.array_equal(catalog[offsets], ids)
            or set(ids).intersection(history) or set(ids).intersection(excluded)):
        raise ValueError("Sequence recommendation returned unavailable notes")
    return tuple(ids)
