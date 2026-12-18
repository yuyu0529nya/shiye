"""Compare serving code with every archived C++ slate, without click labels."""
from collections import Counter, defaultdict
from itertools import groupby
import numpy as np
from backend.online.sequence_experiment import mild
from policy import take, TOPIC, SUB


def main():
    data = take(["public"], "exact")
    expected = np.load("slates-public-exact.npz")["mild"]
    count, seen = Counter(), defaultdict(set)
    n = 0
    for _, group in groupby(range(len(expected)), key=data["t"].__getitem__):
        pending = []
        for i in group:
            uid = int(data["u"][i])
            ids = data["new"][i]
            if data["warm"][i]:
                actual = mild(ids.tolist(), data["score"][i], TOPIC[ids], SUB[ids], count, seen[uid])
                pending.append((uid, actual[:10]))
            else:
                actual = ids
            if not np.array_equal(actual, expected[i]):
                raise ValueError(f"Different order at row {i}")
            n += 1
        for uid, top in pending:
            count.update(top)
            seen[uid].update(top)
    print("Matched", n, "full lists, warm", int(data["warm"].sum()))


if __name__ == "__main__":
    main()
