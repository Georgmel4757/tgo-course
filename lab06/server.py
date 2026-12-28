"""Запуск llama-server, потоковые HTTP-запросы, память и строки журнала."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from common import CTX_SIZE, MAX_NEW_TOKENS, PORT
from qa import count_tokens, parse_response

# Локальный сервер не должен ходить через системный прокси.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def resolve_server(value: str) -> str:
    candidate = Path(value)
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise SystemExit(
        f"llama-server не найден: {value}. Установите llama.cpp или укажите --server / LAB_SERVER."
    )


def server_version(server: str) -> str:
    try:
        result = subprocess.run(
            [server, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except Exception:
        return ""
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def stop_server(proc: subprocess.Popen, log_path: Path | None = None) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    if log_path is not None:
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass


def start_server(server: str, model_path: Path, port: int = PORT) -> tuple[subprocess.Popen, Path]:
    log_path = Path(tempfile.gettempdir()) / f"lab06-llama-{os.getpid()}-{time.time_ns()}.log"
    log_file = open(log_path, "wb")
    args = [
        server,
        "--model", str(model_path),
        "--port", str(port),
        "--ctx-size", str(CTX_SIZE),
        "--parallel", "1",
        "--cache-ram", "0",
        # На машине с GPU отправляем все слои на видеокарту;
        # сборка без GPU этот флаг просто игнорирует.
        "--n-gpu-layers", "all",
    ]
    try:
        proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT)
    except Exception:
        log_file.close()
        log_path.unlink(missing_ok=True)
        raise
    finally:
        log_file.close()

    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            except OSError:
                pass
            stop_server(proc, log_path)
            raise RuntimeError(
                f"llama-server завершился при запуске (код {proc.returncode}) для {model_path.name}.\n{tail}"
            )
        try:
            with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc, log_path
        except Exception:
            pass
        time.sleep(0.2)

    stop_server(proc, log_path)
    raise RuntimeError(f"llama-server не ответил /health за 240 секунд для {model_path.name}")


class RssMonitor:
    """Следит за RSS процесса сервера и запоминает максимум за прогон."""

    def __init__(self, pid: int, interval: float = 0.02) -> None:
        import psutil

        self.process = psutil.Process(pid)
        self.interval = interval
        self.max_rss = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        try:
            rss = self.process.memory_info().rss
        except Exception:
            return
        if rss > self.max_rss:
            self.max_rss = rss

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sample()
        return int(self.max_rss)


def ask_server(prompt: str, port: int = PORT) -> tuple[str, float, float]:
    """Отправить промпт в /completion потоком; вернуть raw, ttft_sec, total_sec."""
    body = {
        "prompt": prompt,
        "n_predict": MAX_NEW_TOKENS,
        "temperature": 0,
        "stream": True,
        "cache_prompt": False,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    parts: list[str] = []
    ttft: float | None = None
    t0 = time.perf_counter()
    with OPENER.open(request, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            content = chunk.get("content", "")
            if content:
                parts.append(content)
                if ttft is None:
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    raw = "".join(parts).strip()
    return raw, ttft, total


def make_row(
    variant: str,
    qid: int,
    warmup: bool,
    top: list[int],
    scores: list[float],
    prompt: str,
    raw: str,
    ttft: float,
    total: float,
    started: str,
) -> dict:
    parsed = parse_response(raw)
    answer = parsed[0] if parsed else None
    source = parsed[1] if parsed else None
    return {
        "variant": variant,
        "id": qid,
        "warmup": bool(warmup),
        "started": started,
        "top": top,
        "scores": scores,
        "prompt_tokens": count_tokens(prompt),
        "output_tokens": count_tokens(raw),
        "ttft_sec": round(ttft, 4),
        "total_sec": round(total, 4),
        "raw": raw,
        "answer": answer,
        "source": source,
    }
