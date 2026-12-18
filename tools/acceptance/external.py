"""Recount request-level scores saved by the matched direct-ranking benchmark."""
import json
import os
from pathlib import Path

import numpy as np
from metrics import paired


def main():
    kd = Path(os.environ["KD"])
    seq = Path(os.environ["LONGSEQ"])
    users = np.load(seq / "hist-test.npz")["user"]
    a = np.load(kd / "per-test-direct.npz")
    old = np.load(seq / "per-test-direct.npz")
    assert len(users) == 11115 and len(np.unique(users)) == 4576
    for key in ("previous", "w_dien", "dcn161"):
        np.testing.assert_allclose(a[key], old[key], rtol=0, atol=1e-10)
    assert all(a[k].shape == (len(users), 4) and np.isfinite(a[k]).all() for k in a)
    metrics = ["MRR@10", "MAP@10", "NDCG@10", "Recall@10"]
    means = {k: dict(zip(metrics, a[k].mean(0).tolist())) for k in a}
    comparisons = {}
    for model in ("previous", "kd", "blend"):
        for base in ("w_dien", "dcn132"):
            diff = a[model] - a[base]
            ci = paired(users, a[model], a[base], fields=metrics)
            row = {}
            for i, field in enumerate(metrics):
                delta, low, high = ci[field]
                row[field] = dict(delta=delta, relative=delta / means[base][field],
                                  low95=low, high95=high,
                                  wins=int((diff[:, i] > 0).sum()),
                                  losses=int((diff[:, i] < 0).sum()),
                                  ties=int((diff[:, i] == 0).sum()))
            comparisons[model + "-" + base] = row
    result = dict(requests=len(users), users=len(np.unique(users)), means=means,
                  comparisons=comparisons)
    Path("external.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
