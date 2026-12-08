"""Train Q/K/V/O LoRA in Qwen4's last full-attention block on Qilin clicks."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

import gguf
import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from fit import (
    AdaptedLinear, ExposureSplit, MARGIN, QwenClickMixer, SEED, STREAMS, WEIGHTS, WIDTH,
    objective, report, write_json,
)


BLOCK = "blk.39."
ATTENTION = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
LABEL_YES = 95761
LABEL_NO = 96994
HEAD_DIM = 256
ROTARY = 64


class AttentionExamples:
    def __init__(self, manifest, paths, partial=False):
        self.rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.values = {}
        for path in paths:
            data = np.memmap(path, mode="r", dtype=np.uint8)
            offset = 0
            while offset < len(data):
                qid, count, length = struct.unpack_from("<III", data, offset)
                if not 2 <= count <= 10 or not count <= length <= 2048 or qid in self.values:
                    raise ValueError(f"Invalid capture header in {path}: {qid}, {count}, {length}")
                offset += 12

                def view(dtype, shape):
                    nonlocal offset
                    value = np.frombuffer(data, dtype=dtype, count=math.prod(shape), offset=offset).reshape(shape)
                    offset += value.nbytes
                    return value

                markers = view("<u4", (count,))
                attention_input = view("<f2", (length, WIDTH))
                residual = view("<f2", (count, STREAMS, WIDTH))
                injection = view("<f4", (count, STREAMS))
                margin = view("<f4", (count,))
                if not (np.all(markers[1:] > markers[:-1]) and int(markers[-1]) == length - 1):
                    raise ValueError(f"Inconsistent click marker positions at {qid}")
                self.values[qid] = (markers, attention_input, residual, injection, margin)
        self.scorable = [row for row in self.rows if row["qid"] in self.values]
        self.features = {}
        for row in self.scorable:
            values = self.values[row["qid"]]
            if len(row["presented"]) != len(values[0]):
                raise ValueError(f"Candidate count changed at {row['qid']}")
            self.features[row["qid"]] = dict(base=values[-1])
        expected = {row["qid"] for row in self.rows if len(row["presented"]) >= 2}
        if not self.values.keys() <= expected or (not partial and self.values.keys() != expected):
            raise ValueError(f"Capture coverage differs from {manifest}")

    def batch(self, rows, device):
        records = [self.values[row["qid"]] for row in rows]
        count = max(len(row[0]) for row in records)
        length = max(len(row[1]) for row in records)
        batch = len(rows)
        attention_input = np.zeros((batch, length, WIDTH), dtype=np.float16)
        residual = np.zeros((batch, count, STREAMS, WIDTH), dtype=np.float16)
        injection = np.zeros((batch, count, STREAMS), dtype=np.float32)
        markers = np.zeros((batch, count), dtype=np.int64)
        labels = np.zeros((batch, count), dtype=np.float32)
        valid = np.zeros((batch, count), dtype=np.bool_)
        for i, (row, (positions, x, res, inject, _)) in enumerate(zip(rows, records, strict=True)):
            items = len(positions)
            attention_input[i, :len(x)] = x
            residual[i, :items] = res
            injection[i, :items] = inject
            markers[i, :items] = positions
            labels[i, :items] = row["labels"]
            valid[i, :items] = True
        return tuple(torch.from_numpy(x).to(device) for x in (attention_input, residual, injection, markers, labels, valid))


class LastAttentionBlock(nn.Module):
    def __init__(self, model, rank, device):
        super().__init__()
        readers = [gguf.GGUFReader(path) for path in sorted(model.parent.glob(model.name.split("-00001")[0] + "-*.gguf"))]
        weights = {tensor.name: tensor for reader in readers for tensor in reader.tensors}
        meta = readers[0].fields
        self.epsilon = meta["qwen4exp.attention.layer_norm_rms_epsilon"].contents()
        self.theta = meta["qwen4exp.rope.freq_base"].contents()
        assert meta["qwen4exp.rope.dimension_count"].contents() == ROTARY
        assert meta["qwen4exp.attention.indexer.top_k"].contents() >= 2048
        self.active_experts = meta["qwen4exp.expert_used_count"].contents()
        self.lora_rank = rank
        self.amp = torch.bfloat16 if device.type == "cuda" else torch.float32

        def load(name):
            tensor = weights[BLOCK + name]
            return gguf.quants.dequantize(tensor.data, tensor.tensor_type).copy()

        self.projections = nn.ModuleList(AdaptedLinear(load(name), rank) for name in ATTENTION)
        for name in ("attn_q_norm", "attn_k_norm", "hc_ffn_norm", "hc_ffn_down_inject",
                     "hc_ffn_up", "ffn_gate_inp", "ffn_gate_inp_shexp", "ffn_gate_shexp",
                     "ffn_up_shexp", "ffn_down_shexp"):
            self.register_buffer(name, torch.from_numpy(load(name + ".weight")), persistent=False)
        for name in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            tensor = weights[BLOCK + name + ".weight"]
            shape = tuple(int(dimension) for dimension in reversed(tensor.shape))
            experts = torch.empty(shape, dtype=self.amp, device=device)
            for start in range(0, len(experts), 16):
                raw = gguf.quants.dequantize(tensor.data[start:start + 16], tensor.tensor_type)
                experts[start:start + len(raw)].copy_(torch.from_numpy(raw))
            self.register_buffer(name, experts, persistent=False)
        self.output = QwenClickMixer(model, LABEL_YES, LABEL_NO, rank)
        self.output.requires_grad_(False)

    def rms(self, x, scale):
        float_x = x.float()
        return float_x * (float_x.square().mean(-1, keepdim=True) + self.epsilon).rsqrt() * scale

    def rotate(self, x, positions):
        exponent = torch.arange(0, ROTARY, 2, dtype=torch.float32, device=x.device) / ROTARY
        phase = positions.float()[..., None, None] * self.theta ** -exponent
        left, right = x[..., :ROTARY].split(ROTARY // 2, dim=-1)
        cosine, sine = phase.cos(), phase.sin()
        return torch.cat((left * cosine - right * sine, right * cosine + left * sine, x[..., ROTARY:]), dim=-1)

    def attention(self, x, markers):
        b, length, _ = x.shape
        q_proj, k_proj, v_proj, o_proj = self.projections
        query_input = x.gather(1, markers[..., None].expand(-1, -1, WIDTH))
        q, gate = q_proj(query_input).reshape(b, -1, 16, 2, HEAD_DIM).unbind(dim=3)
        key = k_proj(x).reshape(b, length, 2, HEAD_DIM)
        value = v_proj(x).reshape(b, length, 2, HEAD_DIM)
        positions = torch.arange(length, device=x.device)[None, :]
        q = self.rotate(self.rms(q, self.attn_q_norm), markers).reshape(b, -1, 2, 8, HEAD_DIM)
        key = self.rotate(self.rms(key, self.attn_k_norm), positions)
        logits = torch.einsum("bmghd,btgd->bghmt", q, key).float() / math.sqrt(HEAD_DIM)
        # The short text prompts fit inside QSA's 2,048-token retrieval budget.
        causal = positions[:, None, None, None, :] <= markers[:, None, None, :, None]
        ratio = logits.masked_fill(~causal, -torch.inf).softmax(dim=-1)
        attended = torch.einsum("bghmt,btgd->bmghd", ratio, value).reshape_as(gate)
        return o_proj((attended * gate.sigmoid()).flatten(-2))

    def feed_forward(self, residual, valid):
        source = self.rms(residual, self.hc_ffn_norm.reshape(STREAMS, WIDTH)).flatten(-2)
        mixed = F.linear(source, self.hc_ffn_down_inject) / STREAMS
        gate = F.linear(F.silu(mixed[..., :-STREAMS]), self.hc_ffn_up)
        combine = (source * gate.sigmoid()).reshape_as(residual).mean(dim=-2)
        tokens = combine[valid]
        chosen, expert_indices = F.linear(tokens, self.ffn_gate_inp).float().topk(self.active_experts, dim=-1)
        mixture = chosen.softmax(dim=-1)
        expert_ids = expert_indices.reshape(-1)
        local = tokens[:, None, :].expand(-1, self.active_experts, -1).reshape(-1, WIDTH).to(self.amp)

        def dispatch(weight, inputs):
            selected = weight.index_select(0, expert_ids)
            return torch.bmm(selected, inputs.unsqueeze(-1)).squeeze(-1)

        expert_out = dispatch(self.ffn_down_exps,
                              F.silu(dispatch(self.ffn_gate_exps, local)) * dispatch(self.ffn_up_exps, local))
        moe = (expert_out.reshape(-1, self.active_experts, WIDTH) * mixture[..., None]).sum(dim=1)
        shared = F.linear(F.silu(F.linear(tokens, self.ffn_gate_shexp)) *
                          F.linear(tokens, self.ffn_up_shexp), self.ffn_down_shexp)
        shared_gate = (tokens * self.ffn_gate_inp_shexp).sum(dim=-1, keepdim=True).sigmoid()
        merged = moe + shared * shared_gate
        final = residual[valid] + 2 * mixed[valid][..., -STREAMS:].sigmoid()[..., None] * merged[:, None, :]
        return self.output(final)

    def forward(self, x, residual, injection, markers, valid):
        attn_output = self.attention(x.float(), markers)
        updated = residual.float() + 2 * injection.sigmoid()[..., None] * attn_output[..., None, :]
        scores = self.feed_forward(updated, valid)
        return torch.zeros(valid.shape, dtype=scores.dtype, device=scores.device).masked_scatter(valid, scores)

    def export(self, path):
        pending = path.with_suffix(".pending")
        writer = gguf.GGUFWriter(pending, "qwen4exp")
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
        writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(self.lora_rank))
        for name, projection in zip(ATTENTION, self.projections, strict=True):
            writer.add_tensor(BLOCK + name + ".lora_a", projection.a.detach().cpu().numpy().astype(np.float16))
            writer.add_tensor(BLOCK + name + ".lora_b", projection.b.detach().cpu().numpy().astype(np.float16))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        pending.replace(path)


@torch.inference_mode()
def predict(model, collection, rows, device, batch=4):
    model.eval()
    predicted = {}
    for offset in range(0, len(rows), batch):
        inputs = rows[offset:offset + batch]
        x, residual, injection, markers, _, valid = collection.batch(inputs, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores = model(x, residual, injection, markers, valid).float().cpu().numpy()
        for row, vec in zip(inputs, scores, strict=True):
            predicted[row["qid"]] = vec[:len(row["presented"])].tolist()
    return predicted


def parity(values, native, threshold):
    predicted, expected = [], []
    for qid in sorted(values):
        predicted.extend(values[qid])
        expected.extend(native[qid]["base"].tolist())
    magnitude = np.abs(np.asarray(predicted) - expected)
    stats = dict(requests=len(values), correlation=float(np.corrcoef(predicted, expected)[0, 1]),
                 p95_abs=float(np.percentile(magnitude, 95)), max_abs=float(magnitude.max()))
    print(json.dumps({"native_parity": stats}), flush=True)
    if stats["correlation"] < 0.993 or stats["p95_abs"] > threshold:
        raise ValueError(f"Last attention implementation differs from native Qwen4: {stats}")
    return stats


def fit(args, model, data, dev, device, world, rank):
    distributed = world > 1
    trainable = [p for p in model.parameters() if p.requires_grad]
    network = DDP(model, device_ids=[device.index], broadcast_buffers=False, init_sync=False) if distributed else model
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.03, fused=device.type == "cuda")
    rng = np.random.default_rng(SEED)
    state = args.output / "resume.pt"
    rows = data.scorable
    started = time.monotonic()
    history = []
    best = -math.inf
    first = 1
    if state.exists():
        resume = torch.load(state, map_location=device, weights_only=False)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = resume["rng"]
        history, best, first = resume["history"], resume["best"], resume["epoch"] + 1
    for epoch in range(first, args.epochs + 1):
        network.train()
        indices = rng.permutation(len(rows))
        # Every rank gets the same number of steps, with at most three repeated requests.
        indices = np.resize(indices, math.ceil(len(indices) / world) * world)[rank::world]
        losses = []
        for step, offset in enumerate(range(0, len(indices), args.batch), 1):
            request = [rows[index] for index in indices[offset:offset + args.batch]]
            x, residual, injection, markers, labels, valid = data.batch(request, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = network(x, residual, injection, markers, valid)
                loss = objective(logits, labels, valid)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if rank == 0 and step % 100 == 0:
                print(json.dumps(dict(epoch=epoch, fit_requests=(offset + len(request)) * world,
                                      recent_loss=float(np.mean(losses[-100:])),
                                      seconds=round(time.monotonic() - started, 1))), flush=True)
        if rank == 0:
            scores = report(dev, predict(model, dev, dev.scorable, device))
            mrr = {name: value["metrics"]["MRR@10"] for name, value in scores.items()}
            weight = max(WEIGHTS, key=lambda item: mrr[f"fusion_{item:g}"])
            trial = dict(epoch=epoch, mrr10=mrr, weight=weight, loss=float(np.mean(losses)))
            print(json.dumps(trial), flush=True)
            history.append(trial)
            if mrr[f"fusion_{weight:g}"] > best:
                best = mrr[f"fusion_{weight:g}"]
                torch.save(model.state_dict(), args.output / "selected.pending")
                (args.output / "selected.pending").replace(args.output / "selected.pt")
                model.export(args.output / "attention-lora.gguf")
                write_json(args.output / "selection.json", dict(epoch=epoch, weight=weight, dev_mrr10=best,
                           train_requests=len(rows), projections=[BLOCK + name for name in ATTENTION],
                           rank=args.rank, trainable_parameters=sum(p.numel() for p in trainable)))
            write_json(args.output / "training.json", dict(epochs=history, seconds=time.monotonic() - started,
                       training_requests=len(rows)))
            pending = state.with_suffix(".pending")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                            history=history, best=best, epoch=epoch), pending)
            pending.replace(state)
        if distributed:
            dist.barrier()


def evaluate(args):
    manifest = args.data / "test.jsonl"
    data = ExposureSplit(manifest, sorted(args.reference.glob("base-*.scores")), dtype=MARGIN)
    current = ExposureSplit(manifest, sorted(args.native.glob("adapted-*.scores")), dtype=MARGIN)
    previous = ExposureSplit(manifest, sorted(args.reference.glob("adapted-*.scores")), dtype=MARGIN)
    selected = json.loads((args.output / "selection.json").read_text())
    old = json.loads((args.reference.parent / "results/selection.json").read_text())
    margins = {qid: row["base"].tolist() for qid, row in current.features.items()}
    previous_margins = {qid: row["base"].tolist() for qid, row in previous.features.items()}
    weight = selected["weight"]
    blend_weights = tuple(dict.fromkeys((0.5, weight))) if weight < 1.0 else (0.5,)
    scores = report(data, margins, weights=blend_weights, intervals=True)
    prior_scores = report(data, previous_margins, weights=(old["weight"],), intervals=True, frozen=False)
    scores["attention_lora"] = scores.pop("qwen4_tuned")
    scores["bert_plus_attention_lora_50_50"] = scores.pop("fusion_0.5")
    if 0 < weight < 1.0 and weight != 0.5:
        scores["bert_plus_attention_lora_dev_selected"] = scores.pop(f"fusion_{weight:g}")
    scores["output_lora"] = prior_scores["qwen4_tuned"]
    scores["bert_plus_output_lora"] = prior_scores[f"fusion_{old['weight']:g}"]
    assert len(data.rows) == 11115 and len(margins) == 11112
    assert abs(scores["bert"]["metrics"]["MRR@10"] - 0.6145120636348572) < 1e-12
    assert abs(scores["output_lora"]["metrics"]["MRR@10"] - 0.5918733800312614) < 1e-12
    result = dict(requests=len(data.rows), scored=len(margins), selection=selected, results=scores,
                  inputs_sha256=hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest(),
                  adapter_sha256=hashlib.sha256((args.output / "attention-lora.gguf").read_bytes()).hexdigest())
    write_json(args.output / "full-evaluation.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train", "check-adapter", "evaluate"))
    for path in ("model", "data", "activations", "output", "native", "reference"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0004)
    args = parser.parse_args()
    if args.stage == "evaluate":
        evaluate(args)
        return
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device(args.device, rank) if args.device == "cuda" else torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model = LastAttentionBlock(args.model, args.rank, device).to(device)
    paths = [args.sample] if args.sample else sorted(args.activations.glob("dev-*.attn"))
    dev = AttentionExamples(args.data / "dev.jsonl", paths, partial=args.sample is not None)
    if args.stage == "check-adapter":
        model.load_state_dict(torch.load(args.output / "selected.pt", map_location=device, weights_only=True))
        native = ExposureSplit(args.data / "dev.jsonl", sorted(args.native.glob("check-*.scores")),
                               partial=True, dtype=MARGIN)
        rows = [row for row in dev.scorable if row["qid"] in native.features]
        stats = parity(predict(model, dev, rows, device), native.features, threshold=0.55)
        write_json(args.output / "native-adapter-parity.json", stats)
        return
    if rank == 0:
        stats = parity(predict(model, dev, dev.scorable[:48], device), dev.features, threshold=0.4)
        if args.stage == "train":
            write_json(args.output / "native-base-parity.json", stats)
    if args.stage == "check":
        return
    if world > 1:
        dist.barrier()
    data = AttentionExamples(args.data / "fit.jsonl", sorted(args.activations.glob("fit-*.attn")))
    fit(args, model, data, dev, device, world, rank)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
