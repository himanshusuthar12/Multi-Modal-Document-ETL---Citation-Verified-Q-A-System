"""Embedding backends.

Default: a deterministic, dependency-free local embedder (hashed char-n-gram
features projected to EMBEDDING_DIM). It is not a semantic model, but combined
with FTS5 keyword search in the hybrid retriever it produces stable, reproducible
retrieval with zero API cost — important for free-tier budgets.

If EMBEDDING_API_BASE is configured, any OpenAI-compatible embeddings endpoint
is used instead (e.g. Gemini / OpenRouter free tiers), with automatic fallback
to the local embedder on failure so ingestion never hard-fails.
"""
from __future__ import annotations

import hashlib
import math
import struct

import httpx

from .. import config

_vec_cache: dict[str, bytes] = {}


def _local_embed(text: str) -> list[float]:
    dim = config.EMBEDDING_DIM
    vec = [0.0] * dim
    tokens = text.lower().split()
    features: list[str] = []
    for tok in tokens:
        cleaned = "".join(ch for ch in tok if ch.isalnum())
        if not cleaned:
            continue
        features.append(cleaned)
        features.extend(cleaned[i : i + 3] for i in range(len(cleaned) - 2))
    # bigrams across token pairs for short queries
    for i in range(len(tokens) - 1):
        features.append(tokens[i] + "_" + tokens[i + 1])
    if not features:
        features = ["<empty>"]
    for feat in features:
        digest = hashlib.md5(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed(text: str) -> list[float]:
    key = text[:2000]
    cached = _vec_cache.get(key)
    if cached is not None:
        return list(struct.unpack(f"{config.EMBEDDING_DIM}f", cached))
    if config.EMBEDDING_API_BASE:
        try:
            vec = _api_embed(text)
        except Exception:  # noqa: BLE001 - never let embeddings break the pipeline
            vec = _local_embed(text)
    else:
        vec = _local_embed(text)
    _vec_cache[key] = struct.pack(f"{config.EMBEDDING_DIM}f", *vec)
    if len(_vec_cache) > 5000:
        _vec_cache.clear()
    return vec


def embed_batch(texts: list[str]) -> list[list[float]]:
    return [embed(t) for t in texts]


def _api_embed(text: str) -> list[float]:
    base = config.EMBEDDING_API_BASE.rstrip("/")
    url = f"{base}/embeddings"
    headers = {"Authorization": f"Bearer {config.EMBEDDING_API_KEY}"}
    resp = httpx.post(
        url,
        json={"model": config.EMBEDDING_MODEL, "input": text[:8000]},
        headers=headers,
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()["data"][0]["embedding"]
    if len(data) != config.EMBEDDING_DIM:
        # Dimension mismatch -> caller falls back to local space; pad/truncate.
        if len(data) < config.EMBEDDING_DIM:
            data = data + [0.0] * (config.EMBEDDING_DIM - len(data))
        else:
            data = data[: config.EMBEDDING_DIM]
    return data


def to_blob(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def from_blob(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    return list(struct.unpack(f"{config.EMBEDDING_DIM}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
