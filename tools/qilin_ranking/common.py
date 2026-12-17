from pathlib import Path

import numpy as np

C = Path("inputs")
splits = ["train", "dev", "test", "gap", "evening"]
seeds = [2301, 2302, 2303]


def static(k):
    return np.load(C / f"static-{k}.npz")["x"]


def extra(k):
    a = [np.load(C / f"{v}-{k}.npz")["x"] for v in ["text", "image"]]
    a.extend([np.load(C / f"{v}-{k}.npy") for v in ["prior", "taste"]])
    a.append(np.load(C / f"similarity-{k}.npy"))
    return np.nan_to_num(np.column_stack(a).astype("f"))
