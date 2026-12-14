#!/usr/bin/env python3
"""Проверка окружения и бесплатный (0 кредитов) smoke-test конфигурации для video-speech-repair-kit."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

DEFAULT_UNOROUTER_URL = "https://api.unorouter.com"
DEFAULT_ELEVENLABS_URL = "https://api.elevenlabs.io"
DEFAULT_GROUPS = {
    "argon": ("gemini-4-argon", "gemini-as-pol-gemini-4-argon"),
    "neon": ("gemini-4-neon", "gemini-anti-pol-gemini-4-neon"),
}


def load_env() -> Optional[Path]:
    """Загружает переменные из .env (текущая папка или корень репозитория), не перезаписывая уже заданные."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    loaded_from: Optional[Path] = None
    for env_path in candidates:
        if not env_path.is_file():
            continue
        if loaded_from is None:
            loaded_from = env_path
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if k and k not in os.environ:
                os.environ[k] = v
    return loaded_from


def require_env(name: str, hint: str = "") -> str:
    """Возвращает непустую переменную окружения или завершает процесс с понятной подсказкой."""
    load_env()
    val = (os.environ.get(name) or "").strip()
    if not val:
        extra = f" ({hint})" if hint else ""
        sys.exit(f"Ошибка: не задана переменная {name}{extra}. Заполните её в файле .env.")
    return val


def mask_present(val: str) -> str:
    """Показывает только статус наличия и длину значения, никогда не печатая сам ключ."""
    v = (val or "").strip()
    if not v:
        return "не задан"
    return f"задан (длина {len(v)} симв.)"


def extract_mono_mp3(src: str, bitrate: str = "64k", ar: int = 24000) -> str:
    """Извлекает аудиодорожку любого аудио/видео во временный моно MP3 для мультимодальной прослушки."""
    fd, tmp_path = tempfile.mkstemp(prefix="vsr_audio_", suffix=".mp3")
    os.close(fd)
    try:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-i", src, "-vn", "-ac", "1", "-ar", str(ar), "-b:a", bitrate, tmp_path,
            ],
            check=True,
        )
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return tmp_path


def ffprobe_info(path: str) -> dict:
    """Возвращает JSON ffprobe по формату и потокам файла."""
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_format", "-show_streams", "-of", "json", path,
        ],
        text=True,
    )
    return json.loads(out)


def check_elevenlabs_subscription(api_key: str) -> tuple[bool, str]:
    """Бесплатный запрос GET /v1/user/subscription (0 кредитов)."""
    base = os.environ.get("ELEVENLABS_BASE_URL", DEFAULT_ELEVENLABS_URL).rstrip("/")
    req = urllib.request.Request(
        f"{base}/v1/user/subscription",
        headers={"xi-api-key": api_key, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tier = data.get("tier", "unknown")
        used = data.get("character_count", 0)
        limit = data.get("character_limit", 0)
        left = max(0, int(limit) - int(used)) if isinstance(limit, int) and isinstance(used, int) else "?"
        return True, f"OK (тариф: {tier}, использовано: {used}/{limit}, осталось: {left} симв.)"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def check_unorouter_reachability(api_key: str) -> tuple[bool, str]:
    """Проверка доступности эндпоинта UnoRouter без списания кредитов на генерацию."""
    base = os.environ.get("UNOROUTER_BASE_URL", DEFAULT_UNOROUTER_URL).rstrip("/")
    req = urllib.request.Request(
        f"{base}/v1/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
        count = len(body.get("data", [])) if isinstance(body, dict) else "?"
        return True, f"OK (HTTP {status}, моделей в каталоге: {count})"
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return False, f"HTTP {e.code} (проверьте UNOROUTER_API_KEY)"
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Проверка окружения и ключей для video-speech-repair-kit.")
    ap.add_argument("--check-api", action="store_true", help="Выполнить бесплатную (0 кредитов) проверку API-ключей.")
    args = ap.parse_args()

    env_path = load_env()
    print("=== Проверка окружения video-speech-repair-kit ===")
    print(f"Python:  {sys.version.split()[0]} (нужен 3.9+)")

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    print(f"ffmpeg:  {ffmpeg_bin or 'НЕ НАЙДЕН'}")
    print(f"ffprobe: {ffprobe_bin or 'НЕ НАЙДЕН'}")

    try:
        import numpy as np
        print(f"numpy:   {np.__version__}")
        numpy_ok = True
    except ImportError:
        print("numpy:   НЕ НАЙДЕН (установите: pip install numpy)")
        numpy_ok = False

    print(f".env:    {env_path if env_path else 'не найден (скопируйте .env.example в .env)'}")

    uno_key = (os.environ.get("UNOROUTER_API_KEY") or "").strip()
    el_key = (os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    el_voice = (os.environ.get("ELEVENLABS_VOICE_ID") or "").strip()

    print(f"UNOROUTER_API_KEY:   {mask_present(uno_key)}")
    print(f"ELEVENLABS_API_KEY:  {mask_present(el_key)}")
    print(f"ELEVENLABS_VOICE_ID: {mask_present(el_voice)}")

    api_ok = True
    if args.check_api:
        print("\n=== Проверка API (0 кредитов) ===")
        if uno_key:
            ok, msg = check_unorouter_reachability(uno_key)
            print(f"UnoRouter:  {msg}")
            api_ok = api_ok and ok
        else:
            print("UnoRouter:  пропущено (не задан UNOROUTER_API_KEY)")

        if el_key:
            ok, msg = check_elevenlabs_subscription(el_key)
            print(f"ElevenLabs: {msg}")
            api_ok = api_ok and ok
        else:
            print("ElevenLabs: пропущено (не задан ELEVENLABS_API_KEY)")

    if sys.version_info < (3, 9) or not ffmpeg_bin or not ffprobe_bin or not numpy_ok:
        sys.exit(1)
    if args.check_api and not api_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
