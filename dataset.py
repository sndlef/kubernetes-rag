"""Load the pinned Kubernetes RAG benchmark from Hugging Face."""

import json
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
REVISION = "f8194207544316e1db44ce1f0e81e5cf34a8055b"
REPOSITORY = "https://huggingface.co/datasets/evgenypal/k8s-docs-rag-bench"
CACHE = ROOT / ".cache" / "benchmark" / REVISION
DIAGNOSTIC_PATHS = (
    "/docs/tasks/debug/",
    "/docs/concepts/workloads/pods/",
    "/docs/concepts/scheduling-eviction/",
    "/docs/concepts/configuration/manage-resources-containers/",
)


def load_records(filename):
    """Download a JSONL file once and read its records."""
    path = CACHE / filename
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        url = f"{REPOSITORY}/resolve/{REVISION}/{filename}"
        try:
            with urlopen(url, timeout=90) as response:
                data = response.read()
        except URLError as error:
            raise RuntimeError(f"Unable to download {url}: {error}") from error
        # Validate before saving so an interrupted download won't poison the cache.
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        return rows
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def diagnostic_corpus():
    rows = load_records("corpus.jsonl")
    return [
        row for row in rows
        if urlsplit(row["url"]).path.startswith(DIAGNOSTIC_PATHS) and row["text"].strip()
    ]


if __name__ == "__main__":
    corpus = diagnostic_corpus()
    questions = load_records("qa_test.jsonl")
    ids = {row["id"] for row in corpus}
    print(f"Downloaded {len(corpus)} diagnostic chunks.")
    print(f"Test questions: {sum(row['source_chunk'] in ids for row in questions)}.")
