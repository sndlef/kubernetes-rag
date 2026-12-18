"""Local web interface for Kubernetes RAG."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

from rag import answer_question


PAGE = Path(__file__).with_name("index.html")
RAG_LOCK = Lock()


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        body = PAGE.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/ask":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError()
            data = json.loads(self.rfile.read(length))
            question = data["question"]
            retriever = data["retriever"]
            if not isinstance(question, str) or retriever not in ("bm25", "semantic"):
                raise ValueError()
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": "Некорректный запрос."})
            return
        try:
            with RAG_LOCK:
                answer, sources = answer_question(question, corpus="benchmark", retriever=retriever)
        except RuntimeError as error:
            self.send_json(502, {"error": str(error)})
            return
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.send_json(500, {"error": f"Не удалось обработать данные RAG: {error}"})
            return
        self.send_json(200, {
            "answer": answer,
            "sources": [
                {"number": number, "title": chunk.title, "url": chunk.url}
                for number, chunk in sources
            ],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Откройте http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
