"""Semantic search with a local Ollama embedding model and cached vectors."""

import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
OLLAMA = "http://127.0.0.1:11434"
MODEL = "qwen3-embedding:0.6b"
BATCH_SIZE = 24
QUERY_INSTRUCTION = "Given a Kubernetes troubleshooting question, retrieve documentation passages that answer it."


def api(path, payload=None):
    request = Request(
        OLLAMA + path,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except URLError as error:
        raise RuntimeError(f"Ollama {path}: {error}. Check the server and model {MODEL}.") from error


def model_digest():
    models = api("/api/tags")["models"]
    for model in models:
        if model["name"] == MODEL:
            return model["digest"]
    raise RuntimeError(f"Run ollama pull {MODEL} first.")


def embed(texts):
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        result = api("/api/embed", {"model": MODEL, "input": batch, "truncate": False})
        embeddings = result.get("embeddings", [])
        if len(embeddings) != len(batch):
            raise RuntimeError("Ollama returned an unexpected number of embeddings.")
        for vector in embeddings:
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

    def search_many(self, questions, limit=5):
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
            results.append([self.chunks[index] for index in ranked[:limit]])
        return results

    def search(self, question, limit=4):
        return self.search_many([question], limit)[0]
