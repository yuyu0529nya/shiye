"""Serve an exact Qilin admission index on a loopback CUDA endpoint."""

from __future__ import annotations

import argparse
import base64
import binascii
from hashlib import sha256
from pathlib import Path

import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.qilin_search_admission import (
    ADMISSION_ROUTE_DEPTH, ADMISSION_VECTOR_BYTES, ADMISSION_VECTOR_WIDTH, ADMISSION_WIRE_LENGTH,
)


class Lookup(BaseModel):
    vector: str = Field(min_length=ADMISSION_WIRE_LENGTH, max_length=ADMISSION_WIRE_LENGTH)
    index_sha256: str = Field(min_length=64, max_length=64)


def load_index(path, expected_sha):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha:
        raise ValueError("Index fingerprint differs from the serving configuration")
    index = faiss.read_index(str(path))
    if not isinstance(index, faiss.IndexIDMap) or index.d != ADMISSION_VECTOR_WIDTH or not index.ntotal:
        raise ValueError("Expected a populated exact search index with note IDs")
    flat = faiss.downcast_index(index.index)
    if not isinstance(flat, faiss.IndexFlatIP):
        raise ValueError("The search endpoint requires the exact inner-product index")
    ids = faiss.vector_to_array(index.id_map)
    if np.any(ids[1:] <= ids[:-1]):
        raise ValueError("The exact index has invalid note IDs")
    values = faiss.rev_swig_ptr(flat.get_xb(), flat.ntotal * flat.d).reshape(flat.ntotal, flat.d)
    vectors = torch.from_numpy(values).to("cuda:0")
    return ids, vectors


def create_app(index_path, index_sha256):
    torch.set_float32_matmul_precision("highest")
    ids, vectors = load_index(index_path, index_sha256)

    def neighbors(vector):
        with torch.inference_mode():
            query = torch.as_tensor(vector, device=vectors.device).reshape(1, -1)
            hits = (query @ vectors.T).topk(min(len(ids), ADMISSION_ROUTE_DEPTH), sorted=True).indices.cpu().numpy()[0]
        return ids[hits].tolist()

    warmup = np.zeros(ADMISSION_VECTOR_WIDTH, dtype=np.float32)
    warmup[0] = 1.
    neighbors(warmup)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health():
        return {"status": "ready", "notes": len(ids), "index_sha256": index_sha256}

    @app.post("/search")
    async def search(payload: Lookup):
        if payload.index_sha256 != index_sha256:
            raise HTTPException(409, "Index fingerprint differs")
        try:
            raw = base64.b64decode(payload.vector, validate=True)
        except (ValueError, binascii.Error) as error:
            raise HTTPException(422, "Invalid query vector encoding") from error
        if len(raw) != ADMISSION_VECTOR_BYTES:
            raise HTTPException(422, "Invalid query vector width")
        vector = np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > .002:
            raise HTTPException(422, "Expected a finite normalized query vector")
        return {"ids": neighbors(vector.copy()), "index_sha256": index_sha256}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--port", type=int, default=19877)
    args = parser.parse_args()
    uvicorn.run(create_app(args.index, args.sha256), host="127.0.0.1", port=args.port, access_log=False)
