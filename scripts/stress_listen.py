#!/usr/bin/env python3
"""Точный слух тонких русских ударений через UnoRouter (Gemini 4 Argon, резерв Neon).

1. Норма: Argon без звука расставляет ударения в тексте сценария по контексту (кэш <script>.stress).
2. Слух: Argon параллельно N раз записывает услышанное с ЗАГЛАВНОЙ ударной гласной.
3. Сравнение: программа выравнивает слова и сравнивает ударные слоги.
4. Судья: текстовый орфоэпический судья снимает допустимые словарные варианты.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_env as ce  # noqa: E402

VOWELS = "аеёиоуыэюя"
ABBR = {"ии", "ai", "ий"}

P_NORM = """Расставь ударения в тексте. В КАЖДОМ слове из двух и более слогов напиши ударную гласную ЗАГЛАВНОЙ буквой,
остальные буквы строчными. Ударение ставь по норме русского литературного языка С УЧЁТОМ КОНТЕКСТА
(падеж и число: «нет нОмера», «принимает номерА»; вид глагола: «вместИт»). Если в тексте стоит знак U+0301, ударение там.
Букву ё пиши как Ё. Латиницу и цифры оставь как есть. Слова не меняй, не добавляй и не убирай.
Ответ JSON: {{"text": "..."}}

Текст:
{script}"""

P_HEAR = """Послушай запись и запиши дословно, что говорит диктор. Твоя главная задача: УСЛЫШАТЬ УДАРЕНИЯ.
В КАЖДОМ слове из двух и более слогов напиши ударную гласную ЗАГЛАВНОЙ буквой ровно так, как её произнёс диктор,
даже если это неправильно. Не исправляй диктора и не подставляй ударение из памяти: только то, что слышно.
Повторы, оговорки и обрывки слов тоже записывай как есть. Остальные буквы строчными, ё пиши как Ё.
Для справки, диктор читал этот текст (но записывай то, что реально прозвучало):
{script}
Ответ JSON: {{"text": "..."}}"""


def call_uno_text(alias: str, api_key: str, base_url: str, parts: list[dict], timeout: int = 120) -> str:
    model, default_group = ce.DEFAULT_GROUPS[alias]
    group = os.environ.get(f"UNO_GROUP_{alias.upper()}", default_group)
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if group:
        headers["X-Group"] = group
    req = urllib.request.Request(
        f"{base_url}/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    txt = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"] if not p.get("thought"))
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip()).strip()
    return json.loads(txt)["text"]


def robust_call(api_key: str, base_url: str, parts: list[dict], timeout: int = 120) -> tuple[str, str]:
    err = ""
    for alias in ("argon", "argon", "neon"):
        try:
            return call_uno_text(alias, api_key, base_url, parts, timeout=timeout), alias
        except Exception as e:
            err = f"{alias}: {e}"
    raise SystemExit("Слух не ответил: " + err)


def toks(text: str) -> list[str]:
    return re.findall(r"[A-Za-zА-Яа-яЁё0-9\u0301]+", text)


def key(w: str) -> str:
    k = w.lower().replace("ё", "е").replace("\u0301", "").strip("-")
    k = re.sub(r"([ое])го(ся)?$", r"\1во\2", k)
    k = re.sub(r"^(ко|ни|)что", r"\1што", k)
    return re.sub(r"^сегодня", "севодня", k)


def stress_pos(w: str):
    vow = [k for k, c in enumerate(w) if c.lower() in VOWELS]
    if len(vow) < 2:
        return None
    if "\u0301" in w:
        idx = w.index("\u0301") - 1
        return vow.index(idx) if idx in vow else None
    up = [n for n, k in enumerate(vow) if w[k].isupper()]
    if len(up) > 1 and vow[0] == 0 and up[0] == 0:
        up = up[1:]
    if up:
        return up[0]
    yo = [n for n, k in enumerate(vow) if w[k] in "ёЁ"]
    return yo[0] if yo else None


def cyr(w: str) -> bool:
    return re.fullmatch(r"[А-Яа-яЁё\u0301-]+", w) is not None


def main() -> None:
    ap = argparse.ArgumentParser(description="Точный слух ударений (Argon + орфоэпический судья).")
    ap.add_argument("media", help="Путь к аудио или видео")
    ap.add_argument("script", help="Путь к .txt со сценарием")
    ap.add_argument("--words", help="Опциональный words.json для привязки секунд")
    ap.add_argument("--runs", type=int, default=3, help="Число параллельных прослушек (по умолчанию 3)")
    ap.add_argument("--timeout", type=int, default=120, help="Таймаут запроса в секундах")
    ap.add_argument("--out", help="Сохранить отчёт JSON")
    args = ap.parse_args()

    api_key = ce.require_env("UNOROUTER_API_KEY", "регистрация: https://unorouter.com/register?aff=RjPc")
    base_url = os.environ.get("UNOROUTER_BASE_URL", ce.DEFAULT_UNOROUTER_URL).rstrip("/")

    script_path = Path(args.script)
    script = script_path.read_text(encoding="utf-8").strip()
    cache = Path(str(script_path) + ".stress")
    if cache.is_file() and json.loads(cache.read_text(encoding="utf-8")).get("src") == script:
        norm_text = json.loads(cache.read_text(encoding="utf-8"))["text"]
    else:
        norm_text, _ = robust_call(api_key, base_url, [{"text": P_NORM.format(script=script)}], timeout=args.timeout)
        cache.write_text(json.dumps({"src": script, "text": norm_text}, ensure_ascii=False), encoding="utf-8")

    tmp_mp3 = ce.extract_mono_mp3(args.media)
    try:
        b64 = base64.b64encode(Path(tmp_mp3).read_bytes()).decode("ascii")
    finally:
        if os.path.exists(tmp_mp3):
            os.unlink(tmp_mp3)

    parts = [
        {"inlineData": {"mimeType": "audio/mpeg", "data": b64}},
        {"text": P_HEAR.format(script=script)},
    ]
    with ThreadPoolExecutor(max_workers=max(1, args.runs)) as ex:
        heard = list(ex.map(lambda _: robust_call(api_key, base_url, parts, timeout=args.timeout), range(max(1, args.runs))))

    exp = toks(norm_text)
    times = None
    if args.words:
        raw_w = json.loads(Path(args.words).read_text(encoding="utf-8"))
        words_list = raw_w.get("words", raw_w) if isinstance(raw_w, dict) else raw_w
        wk = [key(x["w"]) for x in words_list]
        times = {}
        for _, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [key(x) for x in exp], wk, autojunk=False).get_opcodes():
            for d in range(i2 - i1):
                j = min(j1 + d, j2 - 1) if j2 > j1 else max(0, j1 - 1)
                times[i1 + d] = words_list[j]["s"] if words_list else None

    issues = {}
    for txt, _ in heard:
        got = toks(txt)
        sm = difflib.SequenceMatcher(None, [key(x) for x in exp], [key(x) for x in got], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for d in range(i2 - i1):
                    e, g = exp[i1 + d], got[j1 + d]
                    if not cyr(e) or key(e) in ABBR:
                        continue
                    pe, pg = stress_pos(e), stress_pos(g)
                    if pe is not None and pg is not None and pe != pg:
                        k = (i1 + d, "stress")
                        issues.setdefault(
                            k,
                            {
                                "i": i1 + d,
                                "t": (times or {}).get(i1 + d),
                                "word": key(e),
                                "expected": e,
                                "heard": g,
                                "type": "stress",
                                "runs": 0,
                            },
                        )["runs"] += 1
            else:
                ew, gw = exp[i1:i2], got[j1:j2]
                if not any(cyr(x) for x in ew + gw) or not all(cyr(x) for x in ew) or {key(x) for x in ew + gw} <= ABBR:
                    continue
                typ = {"insert": "extra_word", "delete": "missing_word"}.get(tag, "phoneme")
                k = (i1, typ, " ".join(key(x) for x in gw))
                issues.setdefault(
                    k,
                    {
                        "i": i1,
                        "t": (times or {}).get(i1),
                        "word": " ".join(ew),
                        "expected": " ".join(ew),
                        "heard": " ".join(gw),
                        "type": typ,
                        "runs": 0,
                    },
                )["runs"] += 1

    found = sorted(issues.values(), key=lambda x: x["i"])

    def judge(it: dict) -> dict:
        if it["type"] != "stress":
            return it
        ctx = " ".join(exp[max(0, it["i"] - 6): it["i"] + 7])
        q = (
            f"Фраза: «{ctx}». Слово «{it['word']}» в этой фразе диктор произнёс как «{it['heard']}» (ударная гласная заглавная). "
            "Это ударение допустимо по словарям русского литературного языка (орфоэпический словарь, включая допустимые варианты) "
            'в этом контексте? Ответ JSON: {"text": "да"} или {"text": "нет: как правильно"}'
        )
        try:
            verdict, _ = robust_call(api_key, base_url, [{"text": q}], timeout=args.timeout)
        except SystemExit:
            verdict = "нет"
        it["judge"] = verdict
        return it

    with ThreadPoolExecutor(max_workers=4) as ex:
        found = list(ex.map(judge, found))
    found = [x for x in found if not str(x.get("judge", "нет")).lower().startswith("да")]

    res = {
        "models": [m for _, m in heard],
        "expected": norm_text,
        "heard": [t for t, _ in heard],
        "issues": found,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    for it in res["issues"]:
        print(f"{it['type']:12} t={it['t']} {it['word']}: слышно «{it['heard']}», норма «{it['expected']}» ({it['runs']}/{args.runs})")
    print("находок:", len(res["issues"]))


if __name__ == "__main__":
    main()
