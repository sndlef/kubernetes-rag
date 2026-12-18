"""Handle transport and JSON errors from the local Ollama API."""

import json
from http.client import HTTPException
from urllib.error import URLError
from urllib.request import Request, urlopen


def request_json(url, payload, timeout, model):
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except TimeoutError as error:
        raise RuntimeError(f"Ollama: превышено время ожидания ({timeout} с), модель {model}.") from error
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise RuntimeError(f"Ollama: превышено время ожидания ({timeout} с), модель {model}.") from error
        raise RuntimeError(f"Ollama: проверьте сервер и модель {model}. {error}") from error
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Ollama: ошибка соединения с сервером. {error}") from error
    except ValueError as error:
        raise RuntimeError("Ollama вернула некорректный JSON.") from error
    if not isinstance(result, dict):
        raise RuntimeError("Ollama вернула некорректный формат ответа.")
    return result
