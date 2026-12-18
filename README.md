# Kubernetes RAG

Локальный RAG-справочник по диагностике Kubernetes с BM25, семантическим поиском и ответами со ссылками на документацию.

## Установка

Требуются Python 3.10+ и [Ollama](https://ollama.com/download).

```powershell
git clone https://github.com/sndlef/kubernetes-rag.git
cd kubernetes-rag
python -m venv .venv
```

Запустите локальный сервер в отдельном терминале, если Ollama ещё не запущена:

```powershell
ollama serve
```

## Загрузка моделей и датасета

```powershell
ollama pull qwen2.5:3b
ollama pull qwen3-embedding:0.6b
.\.venv\Scripts\python.exe -X utf8 dataset.py
```

Данные и эмбеддинги автоматически кэшируются в `.cache/`.

## Запуск RAG

```powershell
.\.venv\Scripts\python.exe -X utf8 rag.py --corpus benchmark --retriever bm25
.\.venv\Scripts\python.exe -X utf8 rag.py --corpus benchmark --retriever semantic
.\.venv\Scripts\python.exe -X utf8 rag.py --corpus benchmark --retriever semantic --retrieve-only
```

## Сравнение поиска

```powershell
.\.venv\Scripts\python.exe -X utf8 benchmark.py
```

Результаты сохраняются в `benchmark_results.json`.

Датасет: [k8s-docs-rag-bench](https://huggingface.co/datasets/evgenypal/k8s-docs-rag-bench), CC BY 4.0, The Kubernetes Authors (документация), Evgenii Palnikov и Elizaveta Gavrilova ([статья](https://arxiv.org/abs/2605.28222)).
