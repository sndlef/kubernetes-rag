"""Semantic search with a local Ollama embedding model and cached vectors."""

import hashlib
import json
import math
from pathlib import Path
import sys
from ollama_client import request_json


ROOT = Path(__file__).resolve().parent
OLLAMA = "http://127.0.0.1:11434"
MODEL = "qwen3-embedding:0.6b"
BATCH_SIZE = 24
QUERY_INSTRUCTION = "Given a Kubernetes troubleshooting question, retrieve documentation passages that answer it."


def api(path, payload=None):
    return request_json(OLLAMA + path, payload, 180, MODEL)


def model_digest():
    models = api("/api/tags").get("models")
    if not isinstance(models, list):
        raise RuntimeError("Ollama вернула некорректный список моделей.")
    for model in models:
        if isinstance(model, dict) and model.get("name") == MODEL and model.get("digest"):
            return model["digest"]
    raise RuntimeError(f"Модель эмбеддингов не найдена. Выполните ollama pull {MODEL}.")


def embed(texts):
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        result = api("/api/embed", {"model": MODEL, "input": batch, "truncate": False})
        embeddings = result.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise RuntimeError("Ollama вернула неожиданное число эмбеддингов.")
        for vector in embeddings:
            if not isinstance(vector, list) or any(type(value) not in (int, float) for value in vector):
                raise RuntimeError("Ollama вернула некорректный эмбеддинг.")
            norm = math.sqrt(sum(value * value for value in vector))
            if not norm or not math.isfinite(norm):
                raise RuntimeError("Ollama returned an invalid embedding.")
            vectors.append([value / norm for value in vector])
        if len(texts) > BATCH_SIZE and (len(vectors) % (BATCH_SIZE * 3) == 0 or len(vectors) == len(texts)):
            print(f"Embeddings: {len(vectors)}/{len(texts)}", file=sys.stderr, flush=True)
    if vectors and any(len(vector) != len(vectors[0]) for vector in vectors):
        raise RuntimeError("Embedding dimensionality changed.")
    return vectors


class SemanticIndex:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        texts = [f"{chunk.title}\n{chunk.text}" for chunk in self.chunks]
        digest = model_digest()
        signature = hashlib.sha256(
            json.dumps([digest, texts], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        self.cache = ROOT / ".cache" / "embeddings" / f"{signature}.json"
        if self.cache.exists():
            self.vectors = json.loads(self.cache.read_text(encoding="utf-8"))
            if len(self.vectors) != len(texts):
                raise RuntimeError(f"Incomplete vector cache: {self.cache}")
        else:
            self.vectors = embed(texts)
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.cache.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.vectors), encoding="utf-8")
            temporary.replace(self.cache)

    def search_many(self, questions, limit=5, min_score=None):
        inputs = [f"Instruct: {QUERY_INSTRUCTION}\nQuery: {question}" for question in questions]
        results = []
        for query in embed(inputs):
            if self.vectors and len(query) != len(self.vectors[0]):
                raise RuntimeError("Query and document embedding dimensions differ.")
            # Unit-normalized vectors: dot product equals cosine similarity.
            if hasattr(math, "sumprod"):
                scores = [math.sumprod(query, vector) for vector in self.vectors]
            else:
                scores = [sum(a * b for a, b in zip(query, vector)) for vector in self.vectors]
            ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
            results.append([
                self.chunks[index] for index in ranked[:limit]
                if min_score is None or scores[index] >= min_score
            ])
        return results

    def search(self, question, limit=4, min_score=None):
        return self.search_many([question], limit, min_score)[0]
