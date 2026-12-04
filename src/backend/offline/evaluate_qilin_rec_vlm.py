"""Replay a Qilin Qwen2-VL recommendation adapter on the published exposures.

Accepts a local base model, a PEFT adapter directory with classifier.pt, public
Parquet and qrels, and the extracted Qilin image directory. The adaptation follows
RED-Search/Qilin's recommendation VLM evaluator at 299c02667e1dc98dd8e62aa5e13a8e04a9d0363b.
"""

from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import local

import duckdb
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch import nn
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from backend.offline.evaluate_qilin_bm25 import load_examples, metrics
from backend.offline.train_qilin_rec_bert import digest, write_report


MAX_CANDIDATES_PER_FORWARD = 20
MAX_RECENT_COVERS = 10


def load_requests(connection, data_dir, qrels_dir, start, stop):
    examples = load_examples(connection, data_dir, qrels_dir, "recommendation", preserve_candidate_order=True)
    if not 0 <= start < stop <= len(examples):
        raise ValueError(f"Expected 0 <= start < stop <= {len(examples)}")
    shard, = sorted((data_dir / "recommendation_test").glob("train-*.parquet"))
    histories = connection.execute(
        """
        SELECT recent_clicked_note_idxs FROM read_parquet(?, file_row_number = true)
        WHERE file_row_number >= ? AND file_row_number < ?
        ORDER BY file_row_number
        """, [str(shard), start, stop],
    ).fetchall()
    rows = [(query, tuple((history or [])[:MAX_RECENT_COVERS]), candidates, set(positives))
            for (query, candidates, positives), (history,) in zip(examples[start:stop], histories, strict=True)]
    return shard, rows


def load_notes(connection, data_dir, rows, image_dir, cover_paths):
    wanted = {note for _, recent, candidates, _ in rows for note in (*recent, *candidates)}
    shards = sorted(str(path) for path in (data_dir / "notes").glob("train-*.parquet"))
    cover_column, cover_join = "NULL::VARCHAR", ""
    params = [shards, sorted(wanted)]
    if image_dir is not None:
        cover_column = "notes.image_path[1]"
        if cover_paths is not None:
            cover_column = "covers.image_path[1]"
            cover_join = "LEFT JOIN read_parquet(?) covers USING (note_idx)"
            params.append(str(cover_paths))
    notes = connection.execute(
        f"""
        SELECT note_idx, coalesce(note_title, '') || coalesce(note_content, ''), {cover_column}
        FROM read_parquet(?) notes SEMI JOIN (SELECT unnest(?::BIGINT[]) AS note_idx) USING (note_idx)
        {cover_join}
        """, params,
    ).fetchall()
    texts = {note: text for note, text, _ in notes}
    if len(notes) != len(texts) or texts.keys() != wanted:
        raise ValueError("Expected one public record for every requested candidate and history note")
    covers = {}
    for note, _, relative in notes:
        if image_dir is not None and relative:
            path = (image_dir / relative.removeprefix("image/")).resolve()
            if path.is_relative_to(image_dir) and path.is_file():
                covers[note] = path
    return texts, covers


def collage(images):
    width = max(image.width for image in images)
    canvas = Image.new("RGB", (width, sum(image.height for image in images)))
    top = 0
    for image in images:
        canvas.paste(image, ((width - image.width) // 2, top))
        top += image.height
    return canvas.resize((1024, 1024))


def collator(base_dir, mode, texts, covers, *, training=False, record_batches=False):
    worker = local()

    class RequestEncoder:
        def __init__(self):
            self.processor = AutoProcessor.from_pretrained(
                base_dir, local_files_only=True, max_pixels=(100 if training else 10) * 28 * 28, use_fast=False,
            )
            self.processor.tokenizer.padding_side = "right"
            self.blank = Image.new("RGB", (1024, 1024), "white")

        @lru_cache(maxsize=256)
        def cover(self, note):
            if note in covers:
                try:
                    with Image.open(covers[note]) as image:
                        return image.resize((1024, 1024)).convert("RGB")
                except (OSError, ValueError):
                    return self.blank
            return self.blank

        @lru_cache(maxsize=48)
        def history(self, recent):
            return collage([self.cover(note) for note in recent]) if recent else self.blank

        def encode(self, records):
            prompts, images = [], []
            for query, recent, note in records:
                prompt = (
                    f"用户的问题是：{query or ''}\n笔记内容是：{texts[note]}\n"
                    "请你判断笔记是否相关，如果图片不是空白，则也考虑图片内容。"
                )
                content = [{"type": "text", "text": prompt}]
                if mode != "text":
                    content.insert(0, {"type": "image"})
                    cover = self.cover(note)
                    history = tuple((recent or ())[:MAX_RECENT_COVERS])
                    images.append(collage([self.history(history), cover]) if mode == "history" else cover)
                prompts.append(self.processor.apply_chat_template(
                    [{"role": "user", "content": content}], add_generation_prompt=True,
                ))
            return self.processor(text=prompts, padding=True, truncation=True, max_length=1024,
                                  return_tensors="pt", **({"images": images} if images else {}))

    def encode(request):
        if not hasattr(worker, "encoder"):
            worker.encoder = RequestEncoder()
        if record_batches:
            return worker.encoder.encode(request)
        query, recent, candidates, _ = request
        return worker.encoder.encode((query, recent, note) for note in candidates)

    return encode


class VisionReranker(nn.Module):
    def __init__(self, base_dir, checkpoint=None, *, training=False):
        super().__init__()
        base = Qwen2VLForConditionalGeneration.from_pretrained(
            base_dir, local_files_only=True, device_map={"": torch.cuda.current_device()},
            attn_implementation="sdpa", dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4",
                                                  bnb_4bit_compute_dtype=torch.bfloat16),
        )
        base.config.use_cache = False
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        if training:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        if checkpoint is not None:
            self.adapter = PeftModel.from_pretrained(base, checkpoint, is_trainable=training)
        elif training:
            self.adapter = get_peft_model(base, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=.1, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            ))
        else:
            raise ValueError("Evaluation requires a saved adapter and classifier")
        self.classifier = nn.Linear(base.config.text_config.hidden_size, 1).cuda()
        if checkpoint is not None:
            self.classifier.load_state_dict(torch.load(checkpoint / "classifier.pt", map_location="cuda", weights_only=True))

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.adapter.save_pretrained(folder)
        torch.save(self.classifier.state_dict(), folder / "classifier.pt")

    def forward(self, inputs):
        hidden = self.adapter.get_base_model().model(**inputs, use_cache=False).last_hidden_state
        mask = inputs["attention_mask"]
        pooled = (hidden * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9).unsqueeze(1)
        return self.classifier(pooled.float()).view(-1)


def forwards(inputs, size):
    patches = 0
    if "pixel_values" in inputs:
        grids = inputs["image_grid_thw"].prod(dim=1).tolist()
        if len(grids) != size or len(set(grids)) != 1 or inputs["pixel_values"].shape[0] != size * grids[0]:
            raise ValueError("Expected a fixed number of cover patches per candidate")
        patches = grids[0]
    for start in range(0, size, MAX_CANDIDATES_PER_FORWARD):
        stop = min(start + MAX_CANDIDATES_PER_FORWARD, size)
        batch = {key: value[start:stop] for key, value in inputs.items() if key != "pixel_values"}
        if patches:
            batch["pixel_values"] = inputs["pixel_values"][start * patches:stop * patches]
        yield {key: value.to("cuda") for key, value in batch.items()}


@torch.inference_mode()
def replay(model, encode, requests, start, workers, score_file):
    model.eval()
    rankings = []
    partial = score_file.with_suffix(".pending")
    # Bound concurrent image decoding and tokenization to two requests per worker.
    window = 2 * workers
    with partial.open("w", encoding="utf-8", newline="") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.writer(stream)
        writer.writerow(("qid", "pid", "score"))
        for offset in range(0, len(requests), window):
            rows = requests[offset:offset + window]
            for qid, (row, inputs) in enumerate(zip(rows, pool.map(encode, rows), strict=True), start + offset):
                _, _, candidates, positives = row
                scores = [value for batch in forwards(inputs, len(candidates))
                          for value in model(batch).float().cpu().tolist()]
                if len(scores) != len(candidates) or not all(map(math.isfinite, scores)):
                    raise ValueError(f"Invalid model scores for public row {qid}")
                ranking = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
                rankings.append(([note for note, _ in ranking], positives))
                writer.writerows((qid, note, score) for note, score in zip(candidates, scores, strict=True))
    partial.replace(score_file)
    return metrics(rankings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--cover-paths", type=Path,
                        help="Optional Parquet with note_idx and image_path when notes and paths are stored separately")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("history", "candidate", "text"), default="history")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode != "text" and (args.image_dir is None or not args.image_dir.is_dir()):
        parser.error("--image-dir must point to the extracted Qilin images")
    image_dir = args.image_dir.resolve() if args.mode != "text" else None
    with duckdb.connect(config={"threads": "6"}) as connection:
        shard, requests = load_requests(connection, args.data_dir, args.qrels_dir, args.start, args.stop)
        texts, covers = load_notes(connection, args.data_dir, requests, image_dir, args.cover_paths)
    args.output.mkdir(parents=True, exist_ok=True)
    model = VisionReranker(args.base_dir, args.checkpoint)
    encode = collator(args.base_dir, args.mode, texts, covers)
    output = args.output / f"{args.mode}-{args.start:05}-{args.stop:05}"
    scores = output.with_suffix(".csv")
    measured = replay(model, encode, requests, args.start, args.workers, scores)
    report = dict(mode=args.mode, start=args.start, stop=args.stop, requests=len(requests),
                  metrics=measured, batching="request", eval_batch=MAX_CANDIDATES_PER_FORWARD,
                  unique_note_paths=len(covers), score_sha256=digest(scores),
                  test_shard_sha256=digest(shard),
                  qrels_sha256=digest(args.qrels_dir / "recommendation.test.qrels.csv"),
                  checkpoint_sha256={name: digest(args.checkpoint / name) for name in (
                      "adapter_config.json", "adapter_model.safetensors", "classifier.pt",
                  )})
    write_report(output.with_suffix(".json"), report)
    print(measured, flush=True)


if __name__ == "__main__":
    main()
