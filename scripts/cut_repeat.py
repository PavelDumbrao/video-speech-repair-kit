#!/usr/bin/env python3
"""Синхронная вырезка повтора или лишнего хвоста из готового видео строго по паузам.

Примеры:
  1) Убрать хвост с 12.40 с до конца:
     python3 scripts/cut_repeat.py clip.mp4 12.40 end clip_cut.mp4
  2) Вырезать повтор в середине (3.10..4.05 с):
     python3 scripts/cut_repeat.py clip.mp4 3.10 4.05 clip_cut.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_env as ce  # noqa: E402


def shift_words(words_path: Path, cut_start: float, cut_end: float | None, out_path: Path) -> None:
    raw = json.loads(words_path.read_text(encoding="utf-8"))
    is_dict = isinstance(raw, dict) and "words" in raw
    words = raw["words"] if is_dict else raw
    span = (cut_end - cut_start) if cut_end is not None else 0.0
    kept = []
    for w in words:
        s, e = float(w["s"]), float(w["e"])
        if cut_end is None:
            if e <= cut_start + 0.02:
                kept.append(w)
        else:
            if e <= cut_start + 0.02:
                kept.append(w)
            elif s >= cut_end - 0.02:
                nw = dict(w)
                nw["s"] = round(s - span, 3)
                nw["e"] = round(e - span, 3)
                kept.append(nw)
    payload = {**raw, "words": kept} if is_dict else kept
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Вырезка повтора или хвоста видео строго в паузах.")
    ap.add_argument("input_mp4", help="Исходный видеофайл")
    ap.add_argument("cut_start", type=float, help="Начало вырезаемого куска (сек)")
    ap.add_argument("cut_end", help="Конец вырезаемого куска (сек) или 'end' для обрезки до конца")
    ap.add_argument("output_mp4", help="Выходной видеофайл")
    ap.add_argument("--words", help="Необязательный words.json для синхронного сдвига таймингов")
    ap.add_argument("--words-out", help="Куда сохранить обновлённый words.json")
    args = ap.parse_args()

    info = ce.ffprobe_info(args.input_mp4)
    duration = float(info["format"]["duration"])
    cut_start = args.cut_start
    if cut_start <= 0 or cut_start >= duration:
        sys.exit(f"Ошибка: cut_start={cut_start} вне диапазона (0..{duration:.2f}).")

    Path(args.output_mp4).parent.mkdir(parents=True, exist_ok=True)
    end_val: float | None = None

    if args.cut_end.lower() == "end":
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-i", args.input_mp4, "-t", f"{cut_start:.3f}",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                args.output_mp4,
            ],
            check=True,
        )
    else:
        end_val = float(args.cut_end)
        if end_val <= cut_start or end_val >= duration:
            sys.exit(f"Ошибка: cut_end={end_val} должен быть больше cut_start и меньше {duration:.2f}.")
        fc = (
            f"[0:v]trim=0:{cut_start:.3f},setpts=PTS-STARTPTS[v0];"
            f"[0:v]trim={end_val:.3f},setpts=PTS-STARTPTS[v1];"
            f"[v0][v1]concat=n=2:v=1:a=0[v];"
            f"[0:a]atrim=0:{cut_start:.3f},asetpts=PTS-STARTPTS[a0];"
            f"[0:a]atrim={end_val:.3f},asetpts=PTS-STARTPTS[a1];"
            f"[a0][a1]acrossfade=d=0.02[a]"
        )
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-i", args.input_mp4, "-filter_complex", fc,
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                args.output_mp4,
            ],
            check=True,
        )

    if args.words:
        out_w = Path(args.words_out) if args.words_out else Path(args.output_mp4).with_suffix(".words.json")
        shift_words(Path(args.words), cut_start, end_val, out_w)
        print(f"Тайминги обновлены: {out_w}")

    out_dur = float(ce.ffprobe_info(args.output_mp4)["format"]["duration"])
    print(f"Готово: {args.output_mp4} (было {duration:.2f} с -> стало {out_dur:.2f} с)")


if __name__ == "__main__":
    main()
