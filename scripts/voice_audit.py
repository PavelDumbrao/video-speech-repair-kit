#!/usr/bin/env python3
"""Широкий аудит речи «как у логопеда» через UnoRouter (Gemini 4 Argon + Gemini 4 Neon).

Сначала модель записывает фонетическую расшифровку «как реально прозвучало» (нузно, чусел),
а затем сравнивает её со сценарием по 8 типам брака речи.
Подтверждённой считается находка, которую услышали 2+ прогона или обе модели.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_env as ce  # noqa: E402

TYPES = {
    "stress",
    "phoneme",
    "ending",
    "extra_word",
    "missing_word",
    "repeat",
    "slur",
    "intonation",
}

PROMPT = """Ты строгий редактор озвучки. Перед публикацией ролика ты слушаешь запись и ищешь ЛЮБОЙ брак речи,
который заметит русскоязычный зритель. Голос синтетический (нейросеть), поэтому он делает нечеловеческие ошибки:
подменяет звуки, коверкает слова, глотает слоги. Твой слух должен быть как у логопеда.

ШАГ 1. Фонетическая запись. Запиши, что РЕАЛЬНО прозвучало, звук за звуком, а не как слово пишется по правилам.
Если в слове «нужно» прозвучало «з» вместо «ж», пиши «нузно». Если «чисел» прозвучало как «чусел», пиши «чусел».
Не исправляй диктора и не подставляй знакомое слово: языковая догадка здесь главный враг.
Ударную гласную в каждом слове из двух и более слогов пиши ЗАГЛАВНОЙ так, как её сделал диктор.

ШАГ 2. Сравни свою фонетическую запись со сценарием слово за словом и найди все отличия:
- phoneme: подмена или искажение звука: ж/з, ш/с, щ/ш, ч/ц/ть, р/л, л/в, звонкий/глухой не по норме, мягкий/твёрдый,
  лишний звук, потерянный звук, «каша» в середине слова;
- stress: ударение не на том слоге (с учётом падежа и контекста: «нет нОмера», «принимает номерА»);
- ending: искажённое, проглоченное или чужое окончание («работаем» вместо «работает», «занимается» вместо «заниматься»);
- extra_word / missing_word / repeat: лишнее, пропущенное, повторённое слово, заикание, начатое и брошенное слово;
- slur: слово смазано, неразборчиво, шепелявость, металлический или булькающий призвук;
- intonation: явно неестественная интонация (вопрос вместо утверждения, обрыв фразы на середине).
Особенно внимательно слушай шипящие и свистящие (ж, ш, щ, ч, з, с, ц): нейросеть путает их чаще всего.

НЕ считай ошибкой: нормальную разговорную редукцию безударных гласных («малако», «што», окончание «-ова»),
английские названия, прочитанные по-русски (Claude, GitHub, n8n), аббревиатуры по буквам, лёгкую разговорную подачу.
Не придумывай ошибок: если всё чисто, issues пустой.

Сценарий:
<<<
{script}
>>>

Ответ строго JSON (сначала phonetic, потом issues):
{{"phonetic": "фонетическая запись всей записи",
  "issues": [{{"t": секунда, "word": "слово сценария", "heard": "как прозвучало", "type": "phoneme|stress|ending|extra_word|missing_word|repeat|slur|intonation", "how_sure": "уверен|сомневаюсь"}}]}}"""


def model_and_group(alias: str) -> tuple[str, str]:
    model, default_group = ce.DEFAULT_GROUPS[alias]
    env_group = os.environ.get(f"UNO_GROUP_{alias.upper()}")
    return model, (env_group.strip() if env_group else default_group)


def call_uno(alias: str, api_key: str, base_url: str, b64_mp3: str, prompt: str, timeout: int) -> dict:
    model, group = model_and_group(alias)
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "audio/mpeg", "data": b64_mp3}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if group:
        headers["X-Group"] = group

    last_err = ""
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                f"{base_url}/v1beta/models/{model}:generateContent",
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.load(resp)
            parts = raw["candidates"][0]["content"]["parts"]
            txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            txt = re.sub(r"^```(?:json)?|```$", "", txt.strip()).strip()
            parsed = json.loads(txt)
            parsed["issues"] = [i for i in parsed.get("issues", []) if i.get("type") in TYPES]
            parsed["usage"] = raw.get("usageMetadata", {})
            return parsed
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:160]
            last_err = f"HTTP {e.code} {err_body}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:140]}"
        if attempt == 0:
            time.sleep(2)
    return {"err": last_err}


def norm_word(w: str) -> str:
    return re.sub(r"[^\wа-яё]+", "", (w or "").lower().replace("ё", "е"))


def summarize_consensus(results: list[tuple[str, int, dict]]) -> list[dict]:
    """Объединяет находки по (word, type) и выделяет подтверждённые (2+ прогона или обе модели)."""
    buckets: dict[tuple[str, str], dict] = {}
    for alias, run_idx, res in results:
        if "err" in res:
            continue
        seen_in_run = set()
        for issue in res.get("issues", []):
            key = (norm_word(str(issue.get("word", ""))), str(issue.get("type", "")))
            if key in seen_in_run or not key[0]:
                continue
            seen_in_run.add(key)
            item = buckets.setdefault(
                key,
                {
                    "word": issue.get("word", ""),
                    "type": issue.get("type", ""),
                    "heard_variants": [],
                    "times": [],
                    "models": set(),
                    "runs": 0,
                },
            )
            item["runs"] += 1
            item["models"].add(alias)
            heard = str(issue.get("heard", "")).strip()
            if heard and heard not in item["heard_variants"]:
                item["heard_variants"].append(heard)
            t = issue.get("t")
            if isinstance(t, (int, float)):
                item["times"].append(round(float(t), 2))

    confirmed = []
    for item in buckets.values():
        if item["runs"] >= 2 or len(item["models"]) >= 2:
            confirmed.append(
                {
                    "word": item["word"],
                    "type": item["type"],
                    "heard": " / ".join(item["heard_variants"]),
                    "t": min(item["times"]) if item["times"] else None,
                    "runs": item["runs"],
                    "models": sorted(item["models"]),
                }
            )
    confirmed.sort(key=lambda x: (x["t"] if x["t"] is not None else 99999.0, x["word"]))
    return confirmed


def main() -> None:
    ap = argparse.ArgumentParser(description="Двойной логопедический аудит речи через UnoRouter (Argon + Neon).")
    ap.add_argument("media", help="Путь к аудио или видео (.mp4, .mov, .mp3, .wav)")
    ap.add_argument("script", help="Путь к .txt со сценарием (или сам текст сценария)")
    ap.add_argument("--runs", type=int, default=2, help="Сколько прогонов на каждую модель (по умолчанию 2)")
    ap.add_argument("--models", default="argon,neon", help="Список моделей через запятую из argon,neon")
    ap.add_argument("--timeout", type=int, default=120, help="Таймаут одного запроса в секундах")
    ap.add_argument("--out", help="Сохранить подробный JSON-отчёт в файл")
    args = ap.parse_args()

    api_key = ce.require_env("UNOROUTER_API_KEY", "регистрация: https://unorouter.com/register?aff=RjPc")
    base_url = os.environ.get("UNOROUTER_BASE_URL", ce.DEFAULT_UNOROUTER_URL).rstrip("/")

    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in ce.DEFAULT_GROUPS:
            sys.exit(f"Неизвестная модель: {m}. Доступны: {', '.join(ce.DEFAULT_GROUPS)}")

    script_path = Path(args.script)
    script_text = script_path.read_text(encoding="utf-8").strip() if script_path.is_file() else args.script.strip()
    if not script_text:
        sys.exit("Ошибка: пустой сценарий.")

    tmp_mp3 = ce.extract_mono_mp3(args.media)
    try:
        b64 = base64.b64encode(Path(tmp_mp3).read_bytes()).decode("ascii")
    finally:
        if os.path.exists(tmp_mp3):
            os.unlink(tmp_mp3)

    prompt = PROMPT.format(script=script_text)
    jobs = [(m, r + 1) for m in models for r in range(max(1, args.runs))]

    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as ex:
        results = list(ex.map(lambda mr: (mr[0], mr[1], call_uno(mr[0], api_key, base_url, b64, prompt, args.timeout)), jobs))

    for alias, run_idx, res in results:
        if "err" in res:
            print(f"[{alias}#{run_idx}] ОШИБКА: {res['err']}")
            continue
        print(f"[{alias}#{run_idx}] фонетически: {res.get('phonetic', '')[:140]}")
        for issue in res.get("issues", []):
            print(
                f"    - {issue.get('type')} t={issue.get('t')} "
                f"{issue.get('word')} -> «{issue.get('heard')}» ({issue.get('how_sure')})"
            )

    confirmed = summarize_consensus(results)
    print("\n=== Подтверждённые находки (2+ прогона или обе модели) ===")
    if not confirmed:
        print("0 подтверждённых дефектов (проверьте спорные места ушами при необходимости).")
    else:
        for item in confirmed:
            print(
                f"- {item['type']:12} t={item['t']} «{item['word']}» -> «{item['heard']}» "
                f"[{item['runs']} прог., {', '.join(item['models'])}]"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "media": args.media,
            "models": models,
            "runs_per_model": args.runs,
            "confirmed": confirmed,
            "raw_runs": [{"model": m, "run": r, "result": res} for m, r, res in results],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nОтчёт сохранён: {out_path}")


if __name__ == "__main__":
    main()
