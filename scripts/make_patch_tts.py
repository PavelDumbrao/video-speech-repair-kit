#!/usr/bin/env python3
"""Синтез чистой фразы-заплатки или дубля в официальном ElevenLabs с посимвольными таймингами.

Читает ELEVENLABS_API_KEY и ELEVENLABS_VOICE_ID из .env / окружения.
Сохраняет <out_prefix>.mp3 и <out_prefix>.json (sentences, chars, starts, ends).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_env as ce  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Синтез TTS-заплатки через официальный ElevenLabs (/with-timestamps).")
    ap.add_argument("text", help="Путь к .txt с текстом или строка текста напрямую")
    ap.add_argument("out", help="Префикс выходных файлов (создаст <out>.mp3 и <out>.json)")
    ap.add_argument("--voice", help="ID голоса ElevenLabs (по умолчанию ELEVENLABS_VOICE_ID из .env)")
    ap.add_argument("--model", default="eleven_v4_turbo", help="Модель TTS (по умолчанию eleven_v4_turbo)")
    ap.add_argument("--lang", default="ru", help="Код языка ISO 639-1 (по умолчанию ru)")
    ap.add_argument("--seed", type=int, default=11, help="Seed для воспроизводимости (по умолчанию 11)")
    ap.add_argument("--speed", type=float, default=1.0, help="Скорость речи (по умолчанию 1.0)")
    ap.add_argument("--stability", type=float, default=0.5, help="voice_settings.stability (по умолчанию 0.5)")
    ap.add_argument("--similarity", type=float, default=0.85, help="voice_settings.similarity_boost (по умолчанию 0.85)")
    args = ap.parse_args()

    api_key = ce.require_env("ELEVENLABS_API_KEY")
    voice_id = (args.voice or "").strip() or ce.require_env("ELEVENLABS_VOICE_ID", "укажите ID вашего голоса или передайте --voice")
    base_url = os.environ.get("ELEVENLABS_BASE_URL", ce.DEFAULT_ELEVENLABS_URL).rstrip("/")

    txt_path = Path(args.text)
    raw_text = txt_path.read_text(encoding="utf-8") if txt_path.is_file() else args.text
    text = " ".join(raw_text.split())
    if not text:
        sys.exit("Ошибка: пустой текст для синтеза.")

    sents = [s for s in re.split(r"(?<=[.!?…])\s+", text) if s]
    body = {
        "text": text,
        "model_id": args.model,
        "language_code": args.lang,
        "seed": args.seed,
        "voice_settings": {
            "stability": args.stability,
            "similarity_boost": args.similarity,
            "use_speaker_boost": True,
            "speed": args.speed,
        },
    }
    req = urllib.request.Request(
        f"{base_url}/v1/text-to-speech/{voice_id}/with-timestamps?output_format=mp3_44100_128",
        data=json.dumps(body).encode("utf-8"),
        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            cost = resp.headers.get("character-cost")
            req_id = resp.headers.get("request-id")
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read()[:400].decode('utf-8', 'replace')}")

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    mp3_path = Path(str(out_prefix) + ".mp3")
    json_path = Path(str(out_prefix) + ".json")
    mp3_path.write_bytes(base64.b64decode(data["audio_base64"]))

    al = data.get("alignment") or data.get("normalized_alignment")
    if not al:
        sys.exit("ElevenLabs не вернул alignment; тайминги отсутствуют.")
    ch = al["characters"]
    st = al["character_start_times_seconds"]
    en = al["character_end_times_seconds"]
    joined = "".join(ch)

    sentences_out = []
    pos = 0
    for s in sents:
        idx = joined.find(s, pos)
        if idx < 0:
            # На случай, если модель сняла ударения/заглавные в normalized_alignment
            idx = joined.lower().replace("\u0301", "").find(s.lower().replace("\u0301", ""), pos)
        if idx < 0:
            sys.exit(f"Фраза не найдена в таймингах (проверьте нормализацию текста): {s[:60]}")
        end_idx = idx + len(s) - 1
        sentences_out.append({
            "text": s,
            "index": idx,
            "start": round(st[idx], 3),
            "end": round(en[end_idx], 3),
        })
        pos = end_idx + 1

    meta = {
        "model_id": args.model,
        "seed": args.seed,
        "speed": args.speed,
        "sentences": sentences_out,
        "chars": ch,
        "starts": st,
        "ends": en,
    }
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    total_dur = en[-1] if en else 0.0
    extra = f" | cost={cost} симв., request-id={req_id}" if (cost or req_id) else ""
    print(f"Готово: {mp3_path} ({total_dur:.2f} с, seed={args.seed}{extra})")
    print("Фразы для --plan / --slot:")
    for n, item in enumerate(sentences_out):
        dur = item["end"] - item["start"]
        print(f"  {n}: {item['start']:6.2f}-{item['end']:6.2f} ({dur:.2f} с) {item['text']}")


if __name__ == "__main__":
    main()
