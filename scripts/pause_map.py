#!/usr/bin/env python3
"""Карта пауз и речевых отрезков по энергии звука (RMS) с шагом 10 мс.

Границы слота для inpaint_audio.py и cut_repeat.py берите отсюда,
а не из таймингов STT (у распознавателей старт фраз часто сдвигается на 0.3–0.5 с).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import numpy as np

SR = 48000


def compute_pause_map(media_path: str, min_pause: float = 0.06) -> dict:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", media_path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    x = np.frombuffer(raw, np.float32)
    hop = SR // 100  # 10 мс
    n = len(x) // hop
    if n == 0:
        return {"duration": 0.0, "threshold": 0.0, "pauses": [], "speech": []}

    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    thr = float(max(np.percentile(rms, 95) * 0.06, 0.004))
    quiet = rms < thr

    pauses = []
    i = 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * 0.01 >= min_pause:
                pauses.append([round(i * 0.01, 2), round(j * 0.01, 2)])
            i = j
        else:
            i += 1

    speech = []
    prev = 0.0
    total = round(n * 0.01, 2)
    for a, b in pauses + [[total, total]]:
        if a - prev > 0.05:
            speech.append([round(prev, 2), round(a, 2)])
        prev = b

    return {"duration": total, "threshold": round(thr, 5), "pauses": pauses, "speech": speech}


def main() -> None:
    ap = argparse.ArgumentParser(description="Карта пауз и речевых сегментов по уровню звука (RMS).")
    ap.add_argument("media", help="Путь к аудио или видеофайлу")
    ap.add_argument("min_pause_pos", nargs="?", type=float, help="Необязательная мин. пауза в секундах (по умолчанию 0.06)")
    ap.add_argument("--min-pause", type=float, default=None, help="Минимальная длительность паузы в секундах (по умолчанию 0.06)")
    ap.add_argument("--json", action="store_true", help="Вывести результат в JSON")
    args = ap.parse_args()

    mn = args.min_pause if args.min_pause is not None else (args.min_pause_pos if args.min_pause_pos is not None else 0.06)
    data = compute_pause_map(args.media, min_pause=mn)

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    print(f"длина {data['duration']:.2f} с, порог тишины {data['threshold']:.4f}")
    print("паузы:", " ".join(f"[{a:.2f}-{b:.2f}]" for a, b in data["pauses"]))
    print("речь: ", " ".join(f"[{a:.2f}-{b:.2f}]" for a, b in data["speech"]))


if __name__ == "__main__":
    main()
