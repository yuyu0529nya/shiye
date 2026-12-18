"""Single-request CPU model cost with ready features. No API or user events."""
import json
import platform
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import lightgbm as lgb
import numpy as np

from ablation import HARD, read
from profiles import A
from history_io import J
from pool_inputs import prefix, snapshot, features, take
from policy_fit import utility
from decision import front

FILES = {"prior": J / "cal-joint.txt",
         **{k: A / (k + ".lgb") for k in ("weighted", "request", "residual")},
         **{k: HARD / (k + ".lgb") for k in ("exposure", "ctr", "random")}}
SEED, N, WARMUP = 6321, 512, 32


def prepare(name, rows):
    p = prefix(name)
    d = read(name)
    ref = {k: v[rows] for k, v in d.items()}
    raw = np.load(A / (name + "-rank.npy"), mmap_mode="r")[rows]
    chosen = np.load(A / (name + "-chosen.npy"))
    live = take(features(name), chosen)[rows]
    x = np.concatenate([ref["prior"][..., None], raw, live], 2)
    items = snapshot(name)["items"]
    seq = np.load(p + "-seq-content.npy", mmap_mode="r")
    fresh = np.load(p + "-fresh-content.npy", mmap_mode="r")
    bank = np.empty((len(rows), 210, 69), "f")
    for j, i in enumerate(rows):
        v, pos = np.unique(items[i], return_index=True)
        q = pos[np.searchsorted(v, ref["ids"][j])]
        np.testing.assert_array_equal(items[i, q], ref["ids"][j])
        bank[j] = seq[i, q]
        mask = q >= 2700
        bank[j, mask] = fresh[i, q[mask] - 2700]
    profile = np.load(HARD / (name + "-profile.npy"), mmap_mode="r").reshape(-1, 210, 80)[rows]
    exp = np.concatenate([raw[:, :, :37], bank, profile], 2)
    recent = np.load(p + "-nrecent.npy")[rows] > 0
    return x, exp, profile, recent, ref


def run(models, x, exp, profile, recent, ids, mode):
    def predict(k, data):
        return models[k].predict(data, num_threads=1, raw_score=True)

    prior = .75 * predict("prior", x[:, 1:38]) + .25 * x[:, 1]
    x[:, 0] = prior
    weighted = predict("weighted", x).astype("f")
    request = predict("request", x).astype("f")
    residual = predict("residual", x).astype("f") + x[:, 0]
    base = (.25 * x[:, 0].astype("d") + .75 * weighted.astype("d") if recent
            else .5 * request.astype("d") + .5 * residual.astype("d"))
    score = base[None, :].astype("d")
    if mode != "base":
        e = predict("exposure", exp).astype("f")[None, :]
        if mode == "full":
            ctr = predict("ctr", profile).astype("f")[None, :]
            pair = predict("random", profile).astype("f")[None, :]
            score = utility(dict(base=score, exposure=e, signal_ctr=ctr,
                                 signal_random=pair), "random", .25, .60)
        else:
            diff = e - score
            score += .25 * (diff - diff.mean())
    return front(ids[None, :], score)[0][0]


def main():
    models = {k: lgb.Booster(model_file=str(path)) for k, path in FILES.items()}
    n = len(np.load(A / "early-chosen.npy", mmap_mode="r"))
    rng = np.random.default_rng(SEED)
    rows = rng.choice(n, N + WARMUP, replace=False)
    x, exp, profile, recent, ref = prepare("early", rows)
    scores = {"base": ref["base"], "exposure": utility(ref, "random", .25, 0),
              "full": utility(ref, "random", .25, .60)}
    target = {k: front(ref["ids"], v)[0] for k, v in scores.items()}
    elapsed = {k: [] for k in scores}
    cpu = {k: [] for k in scores}
    for i in range(len(rows)):
        modes = list(scores)
        rng.shuffle(modes)
        for mode in modes:
            args = models, x[i], exp[i], profile[i], recent[i], ref["ids"][i], mode
            start = process_time_ns()
            t = perf_counter_ns()
            top = run(*args)
            dt = (perf_counter_ns() - t) / 1e6
            used = (process_time_ns() - start) / 1e6
            np.testing.assert_array_equal(top, target[mode][i])
            if i >= WARMUP:
                elapsed[mode].append(dt)
                cpu[mode].append(used)
    result = dict(seed=SEED, requests=N, warmup=WARMUP, candidates=210, threads=1,
                  scope="ready features to raw top 100, before diversity and slot 10",
                  python=platform.python_version(), lightgbm=lgb.__version__, numpy=np.__version__,
                  cpu=next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                           if s.startswith("model name")),
                  models={k: path.stat().st_size for k, path in FILES.items()})
    for mode, times in elapsed.items():
        keys = list(FILES)[:{"base": 4, "exposure": 5, "full": 7}[mode]]
        result[mode] = dict(model_bytes=sum(result["models"][k] for k in keys),
                            mean_cpu_ms=float(np.mean(cpu[mode])),
                            mean_ms=float(np.mean(times)),
                            **{f"p{q}_ms": float(np.percentile(times, q)) for q in (50, 95, 99)})
    Path("bench.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
