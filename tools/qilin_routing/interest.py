"""The 124 candidate, history and page features used by the two residual trees."""

import numpy as np


def average(values, mask):
    return (values * mask).sum(-1) / mask.sum(-1).clip(1)


class InterestFeatures:
    def __init__(self, text, image, present, attributes):
        """Embedding tables include a final padding row. Attributes do not."""
        self.pad = len(attributes)
        if (text.shape != image.shape or len(text) != self.pad + 1
                or present.shape != (self.pad + 1,) or attributes.shape[1] < 14):
            raise ValueError("Inconsistent note feature tables")
        self.text, self.image = text, image
        self.present = present.astype(bool, copy=False)
        self.meta = np.pad(attributes.astype("f"), ((0, 1), (0, 0)))
        self.meta[:, :11] = np.log1p(np.nan_to_num(self.meta[:, :11]).clip(0, 1e6))
        self.decay = np.exp(-0.27 * np.arange(20))

    def matrix(self, page, history):
        """Return [batch, candidates, 124] without exposure ranks or labels."""
        if page.ndim != 2 or history.shape != (len(page), 20):
            raise ValueError("Expected a page matrix and 20 history slots per request")
        n = page.shape[1]
        # Mask repeats without shifting the remaining history positions.
        repeats = (history[:, None, :] == page[:, :, None]).any(1)
        history = np.where(repeats, self.pad, history)
        ids = np.column_stack([page, history])
        if ids.min() < 0 or ids.max() > self.pad:
            raise ValueError("Invalid note index")
        live = page != self.pad
        seen = (history != self.pad)[:, None, :]
        peers = live[:, None, :] & ~np.eye(n, dtype=bool)[None]
        out = []

        def similarities(values, valid):
            masked = np.where(valid, values, -2.0)
            peak = masked.max(-1)
            weights = valid * self.decay
            mean = average(values, valid)
            weighted = average(values, weights / weights.sum(-1, keepdims=True).clip(0.0001))
            recent = average(values[:, :, :4], valid[:, :, :4])
            older = average(values[:, :, 4:], valid[:, :, 4:])
            first = values[:, :, 0] * valid[:, :, 0]
            relative = peak - np.where(live, peak, -2.0).max(1, keepdims=True)
            best = np.where(valid & live[:, :, None], values, -2.0).max(1, keepdims=True)
            out.extend([
                first, recent, older, peak, mean, weighted, relative, masked.argmax(-1),
                recent - older, peak - mean, average((values - mean[:, :, None]) ** 2, valid),
                ((values >= best - 0.0001) & valid).sum(-1),
            ])
            return peak, weighted, first

        meta = self.meta[ids]
        current, past = meta[:, :n], meta[:, n:]
        for j in (0, 11, 12, 13):
            match = current[:, :, None, j] == past[:, None, :, j]
            same = current[:, :, None, j] == current[:, None, :, j]
            out.extend([
                average(match, seen), average(match[:, :, :4], seen[:, :, :4]),
                match[:, :, 0] * seen[:, :, 0], average(same, peers),
                np.sum(match * seen * self.decay, axis=-1),
            ])
        for j in range(1, 11):
            diff = current[:, :, None, j] - past[:, None, :, j]
            out.extend([
                average(abs(diff), seen), average(abs(diff[:, :, :4]), seen[:, :, :4]),
                abs(diff[:, :, 0]) * seen[:, :, 0], average(diff, seen),
            ])

        text, image = self.text[ids].astype("f"), self.image[ids].astype("f")
        visible = self.present[ids]
        covers, past_covers = visible[:, :n], visible[:, None, n:]
        tx, im = text[:, :n], image[:, :n]
        ht = text[:, n:].transpose(0, 2, 1)
        hi = image[:, n:].transpose(0, 2, 1)
        tt, ii = tx @ ht, im @ hi
        valid = covers[:, :, None] & past_covers & seen
        t = similarities(tt, seen)
        v = similarities(ii, valid)
        similarities(im @ ht, covers[:, :, None] & seen)
        similarities(tx @ hi, past_covers & seen)
        out.extend([covers, (tx * im).sum(-1) * covers,
                    average(tt * ii, valid), average(abs(tt - ii), valid)])
        for a, b in zip(t, v):
            out.extend([a * b, a - b])
        for vectors, valid in [(tx, peers), (im, peers & covers[:, :, None] & covers[:, None, :])]:
            sim = vectors @ vectors.transpose(0, 2, 1)
            out.extend([average(sim, valid), np.where(valid, sim, -2.).max(-1),
                        average(sim ** 2, valid)])
        return np.stack(out, axis=-1).astype("f")


def train_residuals(features, scores, labels, valid, threads=7):
    """Fit click and pairwise residuals on one training fold, never the scored fold.

    Use raw_score=True when predicting. Do not add the initial score twice.
    """
    import lightgbm as lgb

    if scores.shape != labels.shape or valid.shape != scores.shape or features.shape != (*scores.shape, 124):
        raise ValueError("Inconsistent training tensors")
    counts = valid.sum(1)
    if not counts.all():
        raise ValueError("Remove empty pages before training")
    logits = np.where(valid, scores, -np.inf)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    weights = ((0.6 + 2 * prob) / np.sqrt(counts[:, None]))[valid]
    models = {}
    for task in ("binary", "lambdarank"):
        data = lgb.Dataset(
            features[valid], label=labels[valid], init_score=scores[valid].astype("d"),
            weight=weights / weights.mean() if task == "binary" else None,
            group=counts if task == "lambdarank" else None,
        )
        params = dict(
            objective=task, learning_rate=0.045, num_leaves=13, lambda_l2=50,
            min_data_in_leaf=460, feature_fraction=0.67, max_bin=63, verbosity=-1,
            deterministic=True, force_col_wise=True, seed=1224, num_threads=threads,
            lambdarank_truncation_level=8, label_gain=[0, 1],
        )
        models[task] = lgb.train(params, data, num_boost_round=90)
    return models
