"""Combine a user's request-time reading history with a server-side recommendation profile."""

from itertools import zip_longest, islice


def interleave_history(saved, recent):
    """Give recent and saved notes alternating anchor positions, keeping each note once."""
    if not recent:
        return list(saved)
    pairs = zip_longest(recent, saved)
    return list(dict.fromkeys(note for pair in pairs for note in pair if note is not None))


def fuse_reading_rankings(stable, recent, *, limit=100, protected=10):
    """Keep the stable prefix, then take one unseen note from each ranked stream in turn.

    Look at most `limit` entries deep into either stream. A short or empty stream
    gives its unused slots to the other. Input order breaks all ties.
    """
    if not 0 <= protected <= limit:
        raise ValueError("protected must be between zero and limit")
    saved = list(dict.fromkeys(islice(stable, limit)))
    if not limit:
        return []
    result = saved[:protected]
    seen = set(result)
    streams = [iter(islice(recent, limit)), iter(saved[protected:])]
    while streams and len(result) < limit:
        remaining = []
        for stream in streams:
            for note in stream:
                if note not in seen:
                    result.append(note)
                    seen.add(note)
                    remaining.append(stream)
                    break
            if len(result) == limit:
                break
        streams = remaining
    return result


def admit_recent_tail(stable, recent, *, limit=100, slots=10, window=30):
    """Use at most the last ten slots for high-ranked notes missing from the stable list."""
    if not 0 <= slots <= limit or window < 0:
        raise ValueError("invalid admission budget")
    saved = list(dict.fromkeys(islice(stable, limit)))
    seen = set(saved)
    additions = []
    for note in islice(recent, window):
        if len(additions) >= slots:
            break
        if note not in seen:
            additions.append(note)
            seen.add(note)
    return saved[:limit-len(additions)] + additions
