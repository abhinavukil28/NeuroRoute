"""Semantic search over the local knowledge-base documents."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types


_ROOT = Path(__file__).resolve().parent
_MODEL_NAME = "gemini-embedding-001"
_BATCH_SIZE = 20
_RETRY_DELAYS_S = [1, 2, 4, 8]
_CACHE_DIR = _ROOT / "cache"
_DOCS_PATH = _ROOT / "eval" / "kb_docs.json"
_EMBEDDINGS_PATH = _CACHE_DIR / "kb_embeddings.npy"
_INDEX_PATH = _CACHE_DIR / "kb_index.json"
_QUERY_CACHE_DIR = _CACHE_DIR / "embeddings"

load_dotenv(_ROOT / ".env")
_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
_gemini_client = (
    genai.Client(
        api_key=_GEMINI_API_KEY,
        http_options=genai_types.HttpOptions(api_version="v1beta"),
    )
    if _GEMINI_API_KEY
    else None
)

LIVE_EMBEDDING_API_CALLS = 0
_LAST_API_CALL_AT: float | None = None


def _duration_seconds(value: str) -> float | None:
    """Parse a retry duration made of hours, minutes, and/or seconds."""
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", value.lower())
    compact_value = re.sub(r"\s+", "", value.lower())
    if not parts or compact_value != "".join(number + unit for number, unit in parts):
        return None

    unit_seconds = {"h": 3600, "m": 60, "s": 1}
    return sum(float(number) * unit_seconds[unit] for number, unit in parts)


def _suggested_retry_wait(exc: genai_errors.APIError) -> float | None:
    """Read the retry wait from Gemini's error message when it is present."""
    message = str(exc)
    retry_message = re.search(
        r"please retry in\s+((?:\d+(?:\.\d+)?\s*[hms]\s*)+)",
        message,
        re.IGNORECASE,
    )
    if retry_message:
        return _duration_seconds(retry_message.group(1))

    retry_delay = re.search(
        r"""['"]retryDelay['"]\s*:\s*['"]([^'"]+)['"]""",
        message,
        re.IGNORECASE,
    )
    if retry_delay:
        return _duration_seconds(retry_delay.group(1))
    return None


def _normalise(vectors: np.ndarray) -> np.ndarray:
    """Return float32 vectors with unit L2 length."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths)) or np.any(lengths == 0):
        raise ValueError("Embedding response contained an invalid zero-length vector.")
    return vectors / lengths


def _embed(contents: str | list[str], task_type: str) -> list[list[float]]:
    """Call Gemini with quota-aware and transient-error retries."""
    global LIVE_EMBEDDING_API_CALLS, _LAST_API_CALL_AT

    if _gemini_client is None:
        raise RuntimeError("Gemini client is not initialized (missing GEMINI_API_KEY).")

    transient_retries = 0
    rate_limit_retries = 0
    while True:
        if _LAST_API_CALL_AT is not None:
            wait_s = 1 - (time.monotonic() - _LAST_API_CALL_AT)
            if wait_s > 0:
                time.sleep(wait_s)

        LIVE_EMBEDDING_API_CALLS += 1
        _LAST_API_CALL_AT = time.monotonic()
        try:
            response = _gemini_client.models.embed_content(
                model=_MODEL_NAME,
                contents=contents,
                config=genai_types.EmbedContentConfig(task_type=task_type),
            )
        except genai_errors.APIError as exc:
            if task_type == "RETRIEVAL_QUERY":
                time.sleep(1.5)

            if exc.code == 429:
                retry_wait = _suggested_retry_wait(exc)
                if "limit: 0" in str(exc).lower() or (
                    retry_wait is not None and retry_wait > 90
                ):
                    raise RuntimeError(
                        "Embedding quota is not available on this key."
                    ) from exc
                if rate_limit_retries == 5:
                    raise
                wait_s = retry_wait + 2 if retry_wait is not None else 30
                time.sleep(wait_s)
                rate_limit_retries += 1
                continue

            if not 500 <= exc.code < 600:
                raise

            if transient_retries == len(_RETRY_DELAYS_S):
                raise
            time.sleep(_RETRY_DELAYS_S[transient_retries])
            transient_retries += 1
            continue

        except (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.ConnectError,
        ):
            if task_type == "RETRIEVAL_QUERY":
                time.sleep(1.5)
            if transient_retries == len(_RETRY_DELAYS_S):
                raise
            time.sleep(_RETRY_DELAYS_S[transient_retries])
            transient_retries += 1
            continue

        if task_type == "RETRIEVAL_QUERY":
            time.sleep(1.5)
        if not response.embeddings:
            raise RuntimeError("Gemini returned no embeddings.")
        values = []
        for embedding in response.embeddings:
            if embedding.values is None:
                raise RuntimeError("Gemini returned an embedding without vector values.")
            values.append(embedding.values)
        return values


def _load_or_create_document_embeddings(docs: list[dict]) -> np.ndarray:
    """Load cached document vectors or embed and save the current documents."""
    doc_ids = [doc["doc_id"] for doc in docs]
    if _EMBEDDINGS_PATH.exists() and _INDEX_PATH.exists():
        with _INDEX_PATH.open("r", encoding="utf-8") as file:
            index = json.load(file)
        if (
            index.get("model") == _MODEL_NAME
            and index.get("document_count") == len(docs)
            and index.get("doc_ids") == doc_ids
        ):
            embeddings = np.load(_EMBEDDINGS_PATH)
            if embeddings.shape[0] == len(docs):
                return _normalise(embeddings)

    vectors = []
    batch_count = (len(docs) + _BATCH_SIZE - 1) // _BATCH_SIZE
    for batch_number, start in enumerate(
        range(0, len(docs), _BATCH_SIZE), start=1
    ):
        batch = docs[start : start + _BATCH_SIZE]
        vectors.extend(
            _embed([doc["text"] for doc in batch], "RETRIEVAL_DOCUMENT")
        )
        print(
            f"Embedded document batch {batch_number}/{batch_count} "
            f"({len(batch)} documents)."
        )
        if batch_number < batch_count:
            time.sleep(15)

    if len(vectors) != len(docs):
        raise RuntimeError(
            f"Gemini returned {len(vectors)} vectors for {len(docs)} documents."
        )
    embeddings = _normalise(np.asarray(vectors, dtype=np.float32))
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_EMBEDDINGS_PATH, embeddings.astype(np.float32))
    with _INDEX_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "doc_ids": doc_ids,
                "model": _MODEL_NAME,
                "document_count": len(docs),
            },
            file,
            indent=2,
        )
    return embeddings


def _query_embedding(query: str) -> np.ndarray:
    """Load a cached query vector or create and cache it."""
    digest = hashlib.md5((_MODEL_NAME + query).encode("utf-8")).hexdigest()
    cache_path = _QUERY_CACHE_DIR / f"{digest}.npy"
    if cache_path.exists():
        return _normalise(np.load(cache_path).reshape(1, -1))[0]

    vector = _embed(query, "RETRIEVAL_QUERY")[0]
    embedding = _normalise(np.asarray([vector], dtype=np.float32))
    _QUERY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embedding[0].astype(np.float32))
    return embedding[0]


def retrieve(query: str, k: int = 3) -> list[dict]:
    """Return the k most similar knowledge-base documents."""
    if k < 0:
        raise ValueError("k must be non-negative.")
    with _DOCS_PATH.open("r", encoding="utf-8") as file:
        docs = json.load(file)

    document_embeddings = _load_or_create_document_embeddings(docs)
    query_embedding = _query_embedding(query)
    scores = document_embeddings @ query_embedding
    ranked_indices = np.argsort(scores)[::-1][:k]

    return [
        {
            "doc_id": docs[int(index)]["doc_id"],
            "text": docs[int(index)]["text"],
            "score": float(scores[index]),
        }
        for index in ranked_indices
    ]


def format_context(results: list[dict]) -> str:
    """Join retrieved texts with their document IDs as prefixes."""
    return "\n\n".join(f"[{result['doc_id']}] {result['text']}" for result in results)
