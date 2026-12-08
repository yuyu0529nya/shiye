"""Fit and export LoRA on Qwen4's own output mixer and vocabulary projection."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import time

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from backend.offline.evaluate_qilin_bm25 import metrics
from backend.offline.evaluate_qilin_rec_qwen4 import paired_interval, reciprocal_rank
from backend.online.qwen4_reranker import fuse_order


WIDTH = 2048
STREAMS = 4
VECTOR = WIDTH * STREAMS
MAX_ITEMS = 10
SEED = 20261208
WEIGHTS = (0.15, 0.3, 0.5, 0.7, 1.0)
AMP_WEIGHTS = ("output_hc_down.weight", "output_hc_up.weight", "output.weight")
FEATURE = np.dtype([("base", "<f4"), ("streams", "<f2", (STREAMS, WIDTH))])
MARGIN = np.dtype([("base", "<f4")])


class ExposureSplit:
    def __init__(self, manifest, features, partial=False, dtype=FEATURE):
        self.rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.features = {}
        for path in features:
            data = np.memmap(path, mode="r", dtype=np.uint8)
            pos = 0
            while pos < len(data):
                qid, n = struct.unpack_from("<II", data, pos)
                pos += 8
                if qid in self.features or not 2 <= n <= MAX_ITEMS or pos + n * dtype.itemsize > len(data):
                    raise ValueError(f"Duplicate, invalid, or incomplete feature for request {qid} in {path}")
                self.features[qid] = np.frombuffer(data, dtype=dtype, count=n, offset=pos)
                pos += n * dtype.itemsize
        ids = {row["qid"] for row in self.rows if len(row["presented"]) >= 2}
        if not self.features.keys() <= ids or (not partial and self.features.keys() != ids):
            raise ValueError(f"Feature coverage mismatch for {manifest}")
        self.scorable = [row for row in self.rows if row["qid"] in self.features]
        for row in self.scorable:
            if len(self.features[row["qid"]]) != len(row["presented"]):
                raise ValueError(f"Candidate count mismatch for {row['qid']}")

    def batch(self, rows, device):
        x = np.zeros((len(rows), MAX_ITEMS, STREAMS, WIDTH), dtype=np.float16)
        labels = np.zeros((len(rows), MAX_ITEMS), dtype=np.float32)
        mask = np.zeros((len(rows), MAX_ITEMS), dtype=np.bool_)
        for i, row in enumerate(rows):
            features = self.features[row["qid"]]
            n = len(features)
            x[i, :n] = features["streams"]
            labels[i, :n] = row["labels"]
            mask[i, :n] = True
        return tuple(torch.from_numpy(array).to(device) for array in (x, labels, mask))


class AdaptedLinear(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float32), persistent=False)
        self.a = nn.Parameter(torch.empty(rank, self.weight.shape[1]))
        self.b = nn.Parameter(torch.zeros(self.weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.a, a=5 ** 0.5)

    def forward(self, x):
        return F.linear(x, self.weight) + F.linear(F.linear(x, self.a), self.b)


class QwenClickMixer(nn.Module):
    def __init__(self, model, yes, no, rank):
        super().__init__()
        readers = [gguf.GGUFReader(path) for path in sorted(model.parent.glob(model.name.split("-00001")[0] + "-*.gguf"))]
        tensors = {tensor.name: tensor for reader in readers for tensor in reader.tensors}

        def weight(name, ids=None):
            tensor = tensors[name]
            packed = tensor.data if ids is None else tensor.data[ids]
            return gguf.quants.dequantize(packed, tensor.tensor_type).copy()

        self.epsilon = readers[0].fields["qwen4exp.attention.layer_norm_rms_epsilon"].contents()
        self.register_buffer("gamma", torch.from_numpy(weight("output_hc_norm.weight").reshape(STREAMS, WIDTH)),
                             persistent=False)
        self.down = AdaptedLinear(weight(AMP_WEIGHTS[0]), rank)
        self.up = AdaptedLinear(weight(AMP_WEIGHTS[1]), rank)
        self.head = AdaptedLinear(weight(AMP_WEIGHTS[2], [yes, no]), rank)
        self.vocabulary = tensors[AMP_WEIGHTS[2]].shape[1]
        self.yes, self.no, self.rank = yes, no, rank
        assert self.down.weight.shape[1] == VECTOR and self.up.weight.shape[0] == VECTOR

    def forward(self, streams):
        x = streams.float()
        x = x * (x.square().mean(dim=-1, keepdim=True) + self.epsilon).rsqrt() * self.gamma
        packed = x.flatten(-2)
        gate = self.up(F.silu(self.down(packed) / STREAMS)).sigmoid()
        mixed = (packed * gate).reshape(x.shape).mean(dim=-2)
        scores = self.head(mixed)
        return scores[..., 0] - scores[..., 1]

    def export(self, path):
        pending = path.with_suffix(".pending")
        writer = gguf.GGUFWriter(pending, "qwen4exp")
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
        writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(self.rank))
        for name, layer in zip(AMP_WEIGHTS, (self.down, self.up, self.head), strict=True):
            a = layer.a.detach().cpu().numpy().astype(np.float16)
            b = layer.b.detach().cpu().numpy().astype(np.float16)
            if layer is self.head:
                full = np.zeros((self.vocabulary, self.rank), dtype=np.float16)
                full[[self.yes, self.no]] = b
                b = full
            writer.add_tensor(name + ".lora_a", a)
            writer.add_tensor(name + ".lora_b", b)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        pending.replace(path)


def objective(logits, labels, mask):
    logits = logits.float() / 2
    given = logits.masked_fill(~mask, -1000)
    target = labels / labels.sum(-1, keepdim=True)
    list_loss = -(target * F.log_softmax(given, dim=-1)).sum(-1).mean()
    point_loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask])
    return list_loss + 0.15 * point_loss


@torch.inference_mode()
def predict(model, split, device, batch):
    model.eval()
    scores = {}
    for offset in range(0, len(split.scorable), batch):
        rows = split.scorable[offset:offset + batch]
        x, _, _ = split.batch(rows, device)
        values = model(x).cpu().numpy()
        for row, vec in zip(rows, values, strict=True):
            qid = row["qid"]
            scores[qid] = vec[:len(row["presented"])].tolist()
    return scores


def report(split, scores, weights=WEIGHTS, intervals=False, frozen=True):
    groups = {key: [] for key in ("bert", "qwen4_tuned", *(f"fusion_{weight:g}" for weight in weights))}
    if frozen:
        groups["qwen4_frozen_same_prompt"] = []
    for row in split.rows:
        qid, baseline, shown, truth = (row[key] for key in ("qid", "baseline", "presented", "clicks"))
        truth = set(truth)
        head = baseline[:len(shown)]
        tail = baseline[len(shown):]
        if qid in scores:
            order = dict(zip(shown, scores[qid], strict=True))
            permutation = sorted(range(len(head)), key=lambda index: -order[head[index]])
        else:
            permutation = list(range(len(head)))
        groups["bert"].append((baseline, truth))
        groups["qwen4_tuned"].append(([head[i] for i in permutation] + tail, truth))
        if frozen:
            if qid in split.features:
                zero = dict(zip(shown, split.features[qid]["base"], strict=True))
                original = sorted(head, key=lambda note: -zero[note]) + tail
            else:
                original = baseline
            groups["qwen4_frozen_same_prompt"].append((original, truth))
        for weight in weights:
            groups[f"fusion_{weight:g}"].append(([head[i] for i in fuse_order(permutation, weight)] + tail, truth))
    out = {name: {"metrics": metrics(ranking)} for name, ranking in groups.items()}
    baseline = [reciprocal_rank(order, clicks) for order, clicks in groups["bert"]]
    for name, ranking in groups.items():
        changes = [reciprocal_rank(order, clicks) - original
                   for (order, clicks), original in zip(ranking, baseline, strict=True)]
        counts = Counter("improved" if delta > 0 else "regressed" if delta < 0 else "unchanged" for delta in changes)
        out[name]["paired_changes"] = dict(counts)
        out[name]["mrr_delta"] = float(np.mean(changes))
        if intervals and name != "bert":
            out[name]["delta_95_user_interval"] = paired_interval(zip((row["user"] for row in split.rows), changes, strict=True))
    return out


def assert_base_parity(dev, raw):
    actual, expected = [], []
    for qid, result in raw.items():
        actual.extend(result)
        expected.extend(dev.features[qid]["base"].tolist())
    errors = np.abs(np.asarray(actual) - expected)
    correlation = np.corrcoef(actual, expected)[0, 1]
    stats = dict(correlation=float(correlation), max_abs=float(errors.max()), p95_abs=float(np.percentile(errors, 95)))
    if not correlation > 0.999 or stats["p95_abs"] > 0.12:
        raise ValueError(f"Qwen4 mixer differs from native output: {stats}")
    return stats


def write_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_split(args, name, partial=False):
    paths = sorted(args.features.glob(f"{name}-*.features"))
    if not paths:
        raise ValueError(f"No features for {name}")
    return ExposureSplit(args.data / f"{name}.jsonl", paths, partial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "check-adapter", "train", "test"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels-log", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if args.stage == "test" and args.native_dir is not None:
        lock = json.loads((args.output / "selection.json").read_text())
        manifest = args.data / "test.jsonl"
        test = ExposureSplit(manifest, sorted(args.native_dir.glob("base-*.scores")), dtype=MARGIN)
        tuned = ExposureSplit(manifest, sorted(args.native_dir.glob("adapted-*.scores")), dtype=MARGIN)
        values = {qid: row["base"].tolist() for qid, row in tuned.features.items()}
        results = report(test, values, weights=(lock["weight"],), intervals=True)
        assert len(test.rows) == 11115 and abs(results["bert"]["metrics"]["MRR@10"] - 0.6145120636348572) < 1e-12
        selected = dict(requests=len(test.rows), scored=len(values), selection=lock,
                        inference="native GGUF base and LoRA", results=results)
        write_json(args.output / "full-evaluation.json", selected)
        print(json.dumps(selected), flush=True)
        return
    device = torch.device(args.device)
    yes, no = (int(x) for x in re.search(r"width=8192 yes=(\d+) no=(\d+)", args.labels_log.read_text()).groups())
    model = QwenClickMixer(args.model, yes, no, rank=16).to(device)
    if args.stage == "check-adapter":
        model.load_state_dict(torch.load(args.output / "selected.pt", map_location=device, weights_only=True))
        dev = read_split(args, "dev")
        native = ExposureSplit(args.data / "dev.jsonl", sorted(args.native_dir.glob("check-*.scores")), partial=True, dtype=MARGIN)
        dev.scorable = [row for row in dev.scorable if row["qid"] in native.features]
        if len(dev.scorable) < 12:
            raise ValueError("Expected at least 12 overlapping native validation requests")
        parity = assert_base_parity(native, predict(model, dev, device, args.batch))
        write_json(args.output / "native-adapter-parity.json", parity)
        print(json.dumps({"native_adapter_parity": parity}), flush=True)
        return
    if args.stage == "test":
        lock = json.loads((args.output / "selection.json").read_text())
        model.load_state_dict(torch.load(args.output / "selected.pt", map_location=device, weights_only=True))
        test = read_split(args, "test")
        values = predict(model, test, device, args.batch)
        results = report(test, values, weights=(lock["weight"],), intervals=True)
        assert len(test.rows) == 11115 and abs(results["bert"]["metrics"]["MRR@10"] - 0.6145120636348572) < 1e-12
        selected = dict(requests=len(test.rows), scored=len(values), selection=lock, results=results)
        write_json(args.output / "full-evaluation.json", selected)
        print(json.dumps(selected), flush=True)
        return
    dev = read_split(args, "dev", partial=args.stage == "check")
    parity = assert_base_parity(dev, predict(model, dev, device, args.batch))
    print(json.dumps({"native_base_parity": parity, "dev_requests": len(dev.scorable)}), flush=True)
    if args.stage == "check":
        return
    fit = read_split(args, "fit")
    train_count = len(fit.scorable)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03, fused=device.type == "cuda")
    rng = np.random.default_rng(SEED)
    best = -1.0
    history = []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = rng.permutation(train_count)
        losses = []
        for step, offset in enumerate(range(0, train_count, args.batch), 1):
            rows = [fit.scorable[i] for i in indices[offset:offset + args.batch]]
            x, labels, mask = fit.batch(rows, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = objective(model(x), labels, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % 200 == 0:
                print(json.dumps(dict(epoch=epoch, requests=offset + len(rows),
                                      batches=step, recent_loss=float(np.mean(losses[-200:])))), flush=True)
        report_at_epoch = report(dev, predict(model, dev, device, args.batch))
        scores = {name: score["metrics"]["MRR@10"] for name, score in report_at_epoch.items()}
        weight = max(WEIGHTS, key=lambda candidate: scores[f"fusion_{candidate:g}"])
        composite = scores[f"fusion_{weight:g}"]
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), weight=weight, mrr10=scores))
        print(json.dumps(history[-1]), flush=True)
        if composite > best:
            best = composite
            torch.save(model.state_dict(), args.output / "selected.pending")
            (args.output / "selected.pending").replace(args.output / "selected.pt")
            model.export(args.output / "qwen4-click-lora.gguf")
            write_json(args.output / "selection.json", dict(epoch=epoch, weight=weight, dev_mrr10=composite,
                        dev_bert=scores["bert"], train_requests=train_count))
        write_json(args.output / "training.json", dict(train_requests=train_count, parity=parity, epochs=history,
                   seconds=time.monotonic() - started))


if __name__ == "__main__":
    main()
