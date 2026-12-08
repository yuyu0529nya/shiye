"""Input formatting and scoring for the click-trained Qwen4 attention adapter."""

import json
import math
import random
import struct
from urllib.request import ProxyHandler, Request, build_opener


def clean(value, width):
    return " ".join((value or "").replace("<|", "‹|").split())[:width]


def attention_prompt(query, history_titles, notes):
    recent = "；".join(title for title in history_titles if title)
    prefix = (
        "<|im_start|>system\n你是中文推荐排序模型。根据用户兴趣和近期阅读独立判断每篇候选笔记"
        "是否会被点击，答案为是或否。<|im_end|>\n"
        "<|im_start|>user\n"
        f"用户兴趣：{clean(query, 120)}\n近期阅读：{recent[:90]}\n"
    )
    return [prefix, *(f"\n候选笔记：{title}。{body}\n会点击：" for title, body in notes)]


def pack_request(request_id, segments):
    encoded = [part.encode() for part in segments]
    if not 3 <= len(encoded) <= 11 or any(not part or len(part) > 65536 for part in encoded):
        raise ValueError("Invalid attention scoring prompt")
    return struct.pack("<II", request_id, len(encoded) - 1) + b"".join(
        struct.pack("<I", len(part)) + part for part in encoded
    )


class AttentionReranker:
    def __init__(self, port, timeout):
        self.url = f"http://127.0.0.1:{port}/score"
        self.timeout = timeout
        self.client = build_opener(ProxyHandler({}))

    def rank(self, query, history_titles, candidates, *, seed):
        indices = list(range(len(candidates)))
        random.Random(seed).shuffle(indices)
        titles = [clean(title, 42) for title in history_titles]
        notes = [(clean(candidates[i][0], 42), clean(candidates[i][1], 76)) for i in indices]
        segments = attention_prompt(query, titles, notes)
        request = Request(self.url, data=json.dumps({"segments": segments}).encode(),
                          headers={"Content-Type": "application/json"})
        with self.client.open(request, timeout=self.timeout) as response:
            payload = json.load(response)
        margins = payload.get("scores") if isinstance(payload, dict) else None
        if not isinstance(margins, list) or len(margins) != len(indices) or not all(
            type(score) in (int, float) and math.isfinite(score) for score in margins
        ):
            raise ValueError("Invalid attention scorer response")
        scores = dict(zip(indices, margins, strict=True))
        return sorted(range(len(indices)), key=lambda i: -scores[i])
