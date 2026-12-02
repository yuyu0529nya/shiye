"""Earlier same-query clicks as a bounded signal for search reranking."""

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from math import isfinite


DEPTH = 30


def query_key(query):
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def counts(records, note, viewer):
    shown, clicked = records.get(note, ((), ()))
    return len(shown) - (viewer in shown), len(clicked) - (viewer in clicked)


def promote_one(order, evidence, support, shift):
    choices = [((clicked + 1) / (shown + 4), clicked, -i)
               for i, (query_votes, (shown, clicked)) in enumerate(evidence) if query_votes >= support]
    if not choices:
        return order
    index = -max(choices)[2]
    position = max(0, index - shift)
    return order[:position] + [order[index]] + order[position:index] + order[index + 1:]


def parse_records(queries):
    records = {}
    for query, entries in queries.items():
        by_note = {}
        for note, exposed, clicks in entries:
            shown, clicked = frozenset(exposed), frozenset(clicks)
            if (type(note) is not int or note in by_note or not clicked or not clicked <= shown
                    or any(type(user) is not int for user in shown)):
                raise ValueError("Search feedback contains invalid prior voters")
            by_note[note] = shown, clicked
        if not query or query_key(query) != query or not by_note:
            raise ValueError("Search feedback contains an invalid query key")
        records[query] = by_note
    return records


@dataclass(frozen=True)
class SearchQueryFeedback:
    records: dict
    history_sha256: str
    support: int
    shift: int
    supplemental: dict | None = None
    supplemental_ends_before: float | None = None

    @property
    def health(self):
        result = {"queries": len(self.records), "history_sha256": self.history_sha256,
                  "support": self.support, "shift": self.shift}
        if self.supplemental is not None:
            result.update(supplemental_queries=len(self.supplemental), supplemental_ends_before=self.supplemental_ends_before)
        return result

    @classmethod
    def load(cls, config, root, notes):
        raw = (root / config["history"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != config["history_sha256"]:
            raise ValueError("Search feedback history differs from its evaluated fingerprint")
        source = json.loads(raw)
        support, shift = config["support"], config["shift"]
        if (source["schema_version"] != 1 or source["notes"] != notes or source["depth"] != DEPTH
                or source["policy"] != ["query", support, shift] or type(support) is not int
                or type(shift) is not int or (support, shift) != (1, DEPTH - 1)
                or len(source["queries"]) != config["queries"] or not source["queries"]):
            raise ValueError("Search feedback does not match the published catalog and policy")
        records = parse_records(source["queries"])
        if "supplemental" not in source:
            if "supplemental_queries" in config or "supplemental_ends_before" in config:
                raise ValueError("The configured supplemental feedback is missing")
            return cls(records, digest, support, shift)
        supplemental = source["supplemental"]
        cutoff = supplemental["training_ends_before"]
        queries = supplemental["queries"]
        if (type(cutoff) not in (int, float) or not isfinite(cutoff) or cutoff <= source["training_ends_before"]
                or cutoff != config.get("supplemental_ends_before") or not queries
                or len(queries) != config.get("supplemental_queries")):
            raise ValueError("Supplemental search feedback differs from its released cutoff or query count")
        return cls(records, digest, support, shift, parse_records(queries), cutoff)

    def rerank(self, order, query, viewer):
        key = query_key(query)
        for collection in (self.records, self.supplemental or {}):
            records = collection.get(key)
            if records:
                votes = [counts(records, note, viewer) for note, _, _ in order[:DEPTH]]
                if any(clicks >= self.support for _, clicks in votes):
                    return promote_one(order, ((pair[1], pair) for pair in votes), self.support, self.shift)
        return order
