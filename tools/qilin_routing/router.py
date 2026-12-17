"""Offline top-two arbitration for a frozen BERT shortlist. No model or I/O imports."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Optional, Sequence


@dataclass(frozen=True)
class Candidate:
    note: int
    sequence: float
    recent: float
    click: float
    pair: float


@dataclass(frozen=True)
class Decision:
    ranking: tuple[int, ...]
    called: bool
    reason: str


# Arguments are (challenger, incumbent, recent history). Return votes for the
# challenger from 32 readout heads, or None if the scorer is unavailable.
Reviewer = Callable[[int, int, tuple[int, ...]], Optional[int]]


def clip(value: float, limit: float = 0.45) -> float:
    return max(-limit, min(limit, value))


def rerank(
    candidates: Sequence[Candidate],
    history: Sequence[int],
    page_size: int,
    review: Reviewer,
    *,
    guard: bool = False,
) -> Decision:
    """Keep the incumbent order unless both models dispute the same close pair.

    candidates follow BERT order and exclude padding. page_size counts the whole
    page before truncation. history is newest first. No click labels are read.
    """
    ids = {c.note for c in candidates}
    if len(ids) != len(candidates) or not len(ids) <= min(10, page_size):
        raise ValueError("Expected at most ten distinct notes from the page")

    base, proposed, sequence = {}, {}, {}
    for c in candidates:
        if not all(map(isfinite, (c.sequence, c.recent, c.click, c.pair))):
            raise ValueError("A ranking score is not finite")
        sequence[c.note] = c.sequence
        recent = clip(c.recent)
        base[c.note] = c.sequence + recent
        residual = recent + 0.5 * clip(c.click) + 0.5 * clip(c.pair)
        proposed[c.note] = c.sequence + clip(residual, 0.55)

    # Python's stable sort preserves BERT order on a tie.
    original = tuple(sorted(base, key=base.__getitem__, reverse=True))
    if len(ids) < 2 or page_size > 20:
        return Decision(original, False, "page")
    first, second = original[:2]
    if sorted(proposed, key=proposed.__getitem__, reverse=True)[:2] != [second, first]:
        return Decision(original, False, "no_reversal")
    if base[first] - base[second] > 0.060 or proposed[second] - proposed[first] > 0.060:
        return Decision(original, False, "margin")
    if guard and sequence[second] <= sequence[first]:
        return Decision(original, False, "sequence")
    recent_ids = tuple(note for note in history[:4] if note not in ids)
    if not recent_ids:
        return Decision(original, False, "history")

    votes = review(second, first, recent_ids)
    if votes is None:
        return Decision(original, True, "unavailable")
    if type(votes) is not int or not 0 <= votes <= 32:
        raise ValueError("Expected a vote count from 0 to 32")
    if votes < 17:
        return Decision(original, True, "retain")
    return Decision((second, first, *original[2:]), True, "swap")
