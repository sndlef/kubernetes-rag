"""Kubernetes documentation search and grounded answers via local Ollama."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/"
DOCS = "https://kubernetes.io/docs/"
OLLAMA = "http://127.0.0.1:11434/api/generate"
PAGES = (
    "tasks/debug/debug-application/debug-pods",
    "tasks/debug/debug-application/debug-running-pod",
    "concepts/workloads/pods/pod-lifecycle",
    "concepts/configuration/manage-resources-containers",
)
WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
STOP_WORDS = set("a an and are can do does for how i in is it my of on or the to what why with".split())
UNSUPPORTED = "В найденных разделах недостаточно информации для ответа."


@dataclass(frozen=True)
class Chunk:
    title: str
    url: str
    text: str
    id: str = ""


def fetch_page(path, refresh):
    cache = ROOT / ".cache" / (path.rsplit("/", 1)[-1] + ".md")
    if cache.exists() and not refresh:
        return cache.read_text(encoding="utf-8")

    url = RAW + path + ".md"
    try:
        with urlopen(url, timeout=30) as response:
            markdown = response.read().decode("utf-8")
    except URLError as error:
        raise RuntimeError(f"Не удалось загрузить {url}: {error}") from error
    cache.parent.mkdir(exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(markdown, encoding="utf-8")
    temporary.replace(cache)
    return markdown


def sections(markdown):
    metadata = re.match(r"\A---\s*\n(.*?)\n---\s*\n", markdown, re.S)
    title = re.search(r"^title:\s*(.+)$", metadata[1], re.M) if metadata else None
    page_title = title[1].strip().strip('"\'') if title else "Kubernetes"
    if metadata:
        markdown = markdown[metadata.end():]
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    heading, anchor, body = page_title, "", []
    fence = None
    for line in markdown.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker[1][0]
            elif fence == marker[1][0]:
                fence = None
        match = HEADING.match(line) if fence is None else None
        if match:
            yield heading, anchor, "\n".join(body).strip()
            heading = match[2].strip()
            explicit = re.search(r"\s*\{#([^}]+)\}$", heading)
            if explicit:
                anchor = explicit[1]
                heading = heading[:explicit.start()]
            else:
                slug = re.sub(r"[^a-z0-9\s-]", "", heading.lower()).strip()
                anchor = re.sub(r"\s+", "-", slug)
            body = []
        else:
            body.append(line)
    yield heading, anchor, "\n".join(body).strip()


def load_corpus(refresh):
    for path in PAGES:
        for heading, anchor, text in sections(fetch_page(path, refresh)):
            words = list(re.finditer(r"\S+", text))
            for start in range(0, len(words), 160):
                last = min(start + 200, len(words))
                content = text[words[start].start():words[last - 1].end()]
                url = DOCS + path + "/" + ("#" + anchor if anchor else "")
                yield Chunk(heading, url, content)
                if last == len(words):
                    break


def terms(text):
    return [word for word in WORD.findall(text.lower()) if word not in STOP_WORDS]


def query_terms(question):
    aliases = {"под": "pod", "поды": "pods", "завис": "stuck", "застрял": "stuck",
               "ожидание": "pending", "планировщик": "scheduler", "события": "events",
               "проверить": "events"}
    extra = [aliases[word] for word in re.findall(r"[а-яё]+", question.lower()) if word in aliases]
    return set(terms(question) + extra)


class BM25Index:
    """Precompute document frequencies for the original BM25 retriever."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.bags = [Counter(terms(f"{item.title} {item.title} {item.text}")) for item in self.chunks]
        lengths = [bag.total() for bag in self.bags]
        average = sum(lengths) / len(lengths) if lengths else 0
        self.normalizations = [
            1.2 * (0.25 + 0.75 * length / average) if average else 1.2
            for length in lengths
        ]
        frequencies = Counter(word for bag in self.bags for word in bag)
        size = len(self.bags)
        self.idf = {
            word: math.log1p((size - count + 0.5) / (count + 0.5))
            for word, count in frequencies.items()
        }

    def search(self, question, limit=4):
        query = sorted(query_terms(question) & self.idf.keys())
        scores = []
        for index, (bag, normalization) in enumerate(zip(self.bags, self.normalizations)):
            score = sum(
                self.idf[word] * 2.2 * bag[word] / (bag[word] + normalization)
                for word in query
            )
            if score > 0:
                scores.append((score, index))
        ranked = sorted(scores, key=lambda match: (-match[0], match[1]))
        return [self.chunks[index] for _, index in ranked[:limit]]


def retrieve(question, chunks, limit=4):
    return BM25Index(chunks).search(question, limit)


def load_benchmark_corpus():
    from dataset import diagnostic_corpus

    return [
        Chunk(row["title"], row["url"], row["text"], row["id"])
        for row in diagnostic_corpus()
    ]


def generate(question, hits, model):
    evidence = "\n\n".join(f"[{number}] {chunk.title}\n{chunk.text}" for number, chunk in enumerate(hits, 1))
    schema = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "source": {"type": "integer", "minimum": 1, "maximum": len(hits)},
                    },
                    "required": ["text", "source"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["steps"],
        "additionalProperties": False,
    }
    request = Request(
        OLLAMA,
        data=json.dumps({
            "model": model,
            "system": (
                "You are a Kubernetes troubleshooting assistant. Use only the supplied "
                "documentation excerpts as evidence. Answer in Russian, in at most "
                "four concise, distinct steps. For a troubleshooting question, the "
                "first step must give a diagnostic command from the excerpts and explain "
                "what to look for in its output. Explain possible causes conditionally. "
                "Do not repeat advice or infer that everything is working from missing data. "
                "Preserve exact Kubernetes event names, field names and command syntax. "
                "Each step in the JSON is an object containing text and source, the "
                "number of the excerpt supporting that step. If evidence is insufficient, "
                "return an empty steps array."
            ),
            "prompt": (
                f"Вопрос: {question}\n\nФрагменты документации:\n{evidence}\n\n"
                "Сформулируй ответ по-русски: что запустить для диагностики, "
                "какие сообщения искать и как действовать в зависимости от причины. "
                "Если конкретные причины указаны во фрагментах, перечисли их. "
                "Каждый пункт должен быть уникальным и иметь номер источника."
            ),
            "stream": False,
            "format": schema,
            "options": {"temperature": 0},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            payload = json.load(response)
    except URLError as error:
        raise RuntimeError(f"Ollama недоступна или модель {model} не загружена: {error}") from error
    try:
        steps = json.loads(payload["response"])["steps"]
        if not isinstance(steps, list):
            raise ValueError("steps must be a list")
        lines, cited = [], []
        for step in steps:
            source = step["source"]
            answer = step["text"].strip()
            if not answer or type(source) is not int or not 1 <= source <= len(hits):
                raise ValueError("Invalid source or text")
            line = f"- {answer} [{source}]"
            if line not in lines:
                lines.append(line)
            if source not in cited:
                cited.append(source)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError("Ответ модели не прошёл проверку формата и ссылок. Используйте --retrieve-only.") from error
    return "\n".join(lines) if lines else UNSUPPORTED, cited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default="Почему Pod завис в Pending и что проверить?")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--refresh", action="store_true", help="Заново скачать документацию.")
    parser.add_argument("--retrieve-only", action="store_true", help="Вывести найденные фрагменты без Ollama.")
    parser.add_argument("--corpus", choices=["docs", "benchmark"], default="docs")
    parser.add_argument("--retriever", choices=["bm25", "semantic"], default="bm25")
    args = parser.parse_args()

    try:
        chunks = (
            load_benchmark_corpus() if args.corpus == "benchmark"
            else list(load_corpus(args.refresh))
        )
        if args.retriever == "semantic":
            from semantic import SemanticIndex

            hits = SemanticIndex(chunks).search(args.question)
        else:
            hits = retrieve(args.question, chunks)
        if not hits:
            print(UNSUPPORTED)
        elif args.retrieve_only:
            for number, chunk in enumerate(hits, 1):
                print(f"[{number}] {chunk.title}\n{chunk.url}\n{chunk.text}\n")
        else:
            answer, cited = generate(args.question, hits, args.model)
            print(answer)
            if cited:
                print("\nИсточники")
                for number in cited:
                    chunk = hits[number - 1]
                    print(f"[{number}] {chunk.title} — {chunk.url}")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
