"""Train the Qilin rolling recommendation admission model from frozen features."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np


def fit(path, unobserved_weight):
    with np.load(path, allow_pickle=False) as archive:
        features = archive["features"]
        labels = archive["labels"]
        observed = archive["observed"]
        groups = archive["groups"]
        names = archive["feature_names"].tolist()
    if features.ndim != 2 or not len(features) or not features.shape[1]:
        raise ValueError("Expected a nonempty two-dimensional feature matrix")
    if (labels.shape != (len(features),) or observed.shape != labels.shape
            or not np.isin(labels, (0, 1)).all() or not np.isin(observed, (0, 1)).all()):
        raise ValueError("Each candidate needs a binary click and exposure flag")
    if (groups.ndim != 1 or groups.dtype.kind not in "iu" or np.any(groups <= 0)
            or groups.sum() != len(features)):
        raise ValueError("Positive integer groups must partition the feature rows by request")
    if (not isinstance(names, list) or len(names) != features.shape[1]
            or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected a distinct name for each feature column")
    if not 0 < unobserved_weight <= 1:
        raise ValueError("The unobserved candidate weight must be in (0, 1]")
    exposures = observed.astype(bool)
    clicked = labels == 1
    if not exposures[clicked].all():
        raise ValueError("A click must belong to an exposed candidate")
    weight = np.where(exposures | clicked, 1., unobserved_weight)
    dataset = lgb.Dataset(features, label=labels, group=groups.tolist(), weight=weight,
                          feature_name=names)
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[3, 10],
        num_leaves=15,
        min_data_in_leaf=90,
        learning_rate=.045,
        lambda_l2=5.,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        num_threads=6,
        seed=52,
    )
    model = lgb.train(params, dataset, num_boost_round=100)
    counts = dict(
        requests=len(groups), candidates=len(labels), recorded_clicks=int(clicked.sum()),
        recorded_exposures=int(exposures.sum()), weights_unknown=unobserved_weight,
    )
    return model, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="Frozen candidate feature archive")
    parser.add_argument("--output", type=Path, required=True, help="LightGBM model path")
    parser.add_argument("--unobserved-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.features.resolve() == args.output.resolve():
        parser.error("Use different paths for the feature archive and model")
    model, counts = fit(args.features, args.unobserved_weight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{args.output.name}.", dir=args.output.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        model.save_model(str(pending))
        checksum = hashlib.sha256(pending.read_bytes()).hexdigest()
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    print(json.dumps(dict(model_sha256=checksum, lightgbm=lgb.__version__, **counts), indent=2))


if __name__ == "__main__":
    main()
