# Kubernetes RAG

Локальный RAG-справочник по диагностике Kubernetes с BM25, семантическим поиском и ответами со ссылками на документацию.

## Установка

Требуются Python 3.10+ и [Ollama](https://ollama.com/download).

```powershell
git clone https://github.com/sndlef/kubernetes-rag.git
cd kubernetes-rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Проект использует стандартную библиотеку Python. Ollama устанавливается отдельно.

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
.\.venv\Scripts\python.exe -X utf8 app.py
```

Откройте [http://127.0.0.1:8000](http://127.0.0.1:8000), введите вопрос и выберите метод поиска. Интерфейс использует корпус датасета `benchmark`.

Запуск в терминале:

```powershell
.\.venv\Scripts\python.exe -X utf8 rag.py --corpus benchmark --retriever bm25
.\.venv\Scripts\python.exe -X utf8 rag.py --corpus benchmark --retriever semantic
.\.venv\Scripts\python.exe -X utf8 rag.py --corpus benchmark --retriever semantic --retrieve-only
```

Добавьте вопрос в кавычках в конец команды. При пустом запросе или отсутствии достаточного контекста RAG сообщает об этом без списка источников. Перед генерацией модель проверяет, есть ли во фрагментах ответ и требует ли запрос фактических данных о текущем состоянии кластера. Ответ формируется по выбранному фрагменту и получает ссылку на него. Семантический поиск отбрасывает фрагменты с косинусным сходством ниже 0.55, а BM25 при необходимости проверяет до 12 найденных фрагментов группами по четыре.

`--retrieve-only` показывает кандидатов поиска без проверки ответимости и генерации. Ошибки Ollama, тайм-ауты и некорректный формат ответа завершают команду с понятным сообщением и кодом 1.

## Сравнение поиска

```powershell
.\.venv\Scripts\python.exe -X utf8 benchmark.py
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
```

Результаты сравнения поиска до проверки ответимости сохраняются в `benchmark_results.json`.

Датасет: [k8s-docs-rag-bench](https://huggingface.co/datasets/evgenypal/k8s-docs-rag-bench), CC BY 4.0, The Kubernetes Authors (документация), Evgenii Palnikov и Elizaveta Gavrilova ([статья](https://arxiv.org/abs/2605.28222)).
