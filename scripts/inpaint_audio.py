#!/usr/bin/env python3
"""Хирургическая вклейка чистых фраз из make_patch_tts.py в звуковую дорожку по границам пауз.

Режимы:
  1) --plan plan.json   (список [[номер_фразы, [[start, end], ...]], ...], поддерживается null)
  2) --slot START END   (быстрая вклейка фразы 0 целиком в отрезок START..END без ручного JSON)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
import numpy as np

SR = 48000


def load_mono(path: str) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).copy()


def save_wav16(path: str, x: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())


def stretch_audio(seg: np.ndarray, target_sec: float, tmp_dir: str) -> tuple[np.ndarray, float]:
    cur_sec = len(seg) / SR
    if cur_sec <= 0:
        return seg, 1.0
    factor = target_sec / cur_sec
    if abs(factor - 1.0) < 0.015:
        return seg, factor
    # atempo в ffmpeg принимает 0.5..2.0 за один фильтр (при необходимости можно каскадировать)
    tempo = 1.0 / factor
    filters = []
    while tempo < 0.5:
        filters.append("atempo=0.5")
        tempo /= 0.5
    while tempo > 2.0:
        filters.append("atempo=2.0")
        tempo /= 2.0
    filters.append(f"atempo={tempo:.5f}")
    a = os.path.join(tmp_dir, "in.wav")
    b = os.path.join(tmp_dir, "out.wav")
    save_wav16(a, seg)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", a, "-filter:a", ",".join(filters), "-ar", str(SR), "-ac", "1", b],
        check=True,
    )
    return load_mono(b), factor


def main() -> None:
    ap = argparse.ArgumentParser(description="Хирургическая вклейка TTS-заплатки в аудиодорожку.")
    ap.add_argument("take_json", help="JSON таймингов от make_patch_tts.py")
    ap.add_argument("take_mp3", help="MP3-файл заплатки от make_patch_tts.py")
    ap.add_argument("orig_wav", help="Исходная аудиодорожка (WAV/MP3/MP4)")
    ap.add_argument("out_wav", help="Выходной сшитый WAV (48 кГц)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", help="JSON-файл плана: [[sent_idx, [[start, end], ...]], ...]")
    mode.add_argument("--slot", nargs=2, type=float, metavar=("START", "END"), help="Вклеить фразу 0 в интервал START..END (сек)")
    ap.add_argument("--sentence", type=int, default=0, help="Номер фразы для --slot (по умолчанию 0)")
    ap.add_argument("--pre", type=float, default=0.07, help="Запас тишины до первого звука заплатки (сек, по умолчанию 0.07)")
    ap.add_argument("--post", type=float, default=0.15, help="Запас тишины после последнего звука (сек, по умолчанию 0.15)")
    ap.add_argument("--fade", type=float, default=0.025, help="Равномощный кроссфейд на стыках (сек, по умолчанию 0.025)")
    ap.add_argument("--min-stretch", type=float, default=0.75, help="Минимальный безопасный коэффициент длительности (0.75)")
    ap.add_argument("--max-stretch", type=float, default=1.35, help="Максимальный безопасный коэффициент длительности (1.35)")
    ap.add_argument("--force", action="store_true", help="Не останавливаться при выходе коэффициента растяжения за коридор")
    args = ap.parse_args()

    if args.slot:
        plan_items = [(args.sentence, [(float(args.slot[0]), float(args.slot[1]))])]
    else:
        raw_plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        plan_items = [(int(i), [tuple(x) if x else None for x in sl]) for i, sl in raw_plan]

    take = json.loads(Path(args.take_json).read_text(encoding="utf-8"))
    sents = take["sentences"]
    st_arr, en_arr = take["starts"], take["ends"]

    tts = load_mono(args.take_mp3)
    orig = load_mono(args.orig_wav)
    out = orig.copy()

    hop_10ms = SR // 100
    n_frames = len(orig) // hop_10ms
    env = np.sqrt((orig[: n_frames * hop_10ms].reshape(n_frames, hop_10ms) ** 2).mean(axis=1))
    thr = max(float(np.percentile(env, 95)) * 0.06, 0.004)

    fade = max(1, int(args.fade * SR))
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    tmp_dir = tempfile.mkdtemp(prefix="vsr_inpaint_")
    log = []

    try:
        for si, slots in plan_items:
            if si < 0 or si >= len(sents):
                sys.exit(f"Ошибка: фразы №{si} нет в {args.take_json} (всего {len(sents)}).")
            s = sents[si]
            txt = s["text"]
            i0 = s["index"]
            letters = [i0 + m for m, c in enumerate(txt) if c.isalpha()]
            commas = [i0 + m for m, c in enumerate(txt) if c in ",:;"][: len(slots) - 1]
            if len(commas) != len(slots) - 1:
                sys.exit(f"Фраза {si}: запятых {len(commas)}, а отрезков в плане {len(slots)}.")

            cut = [i0 - 1] + commas + [i0 + len(txt)]
            parts = []
            for k in range(len(slots)):
                ls = [j for j in letters if cut[k] < j < cut[k + 1]]
                if not ls:
                    sys.exit(f"Фраза {si}, часть {k}: нет букв в отрезке.")
                sp0, sp1 = st_arr[ls[0]], en_arr[ls[-1]]
                lo = (sents[si - 1]["end"] + 0.01 if si > 0 else 0.0) if k == 0 else parts[-1][3] + 0.005
                nxt = [j for j in letters if j > ls[-1]]
                hi = (
                    (sents[si + 1]["start"] - 0.01 if si + 1 < len(sents) else len(tts) / SR)
                    if k == len(slots) - 1
                    else st_arr[nxt[0]] - 0.005
                )
                parts.append((max(sp0 - args.pre, lo, 0.0), min(sp1 + args.post, hi), sp0, sp1))

            live = [(p, o) for p, o in zip(parts, slots) if o]
            if not live:
                continue

            o_rms = float(np.sqrt(np.mean(np.concatenate([orig[int(x * SR) : int(y * SR)] for _, (x, y) in live]) ** 2)))
            t_rms = float(np.sqrt(np.mean(np.concatenate([tts[int(p[2] * SR) : int(p[3] * SR)] for p, _ in live]) ** 2)))
            gain = float(np.clip(o_rms / (t_rms + 1e-9), 0.4, 2.5))

            for (pa, pb, sp0, sp1), (oa, ob) in live:
                if ob <= oa:
                    sys.exit(f"Некорректный слот [{oa}, {ob}].")
                raw_stretch = (ob - oa) / max(1e-4, sp1 - sp0)
                if not (args.min_stretch <= raw_stretch <= args.max_stretch):
                    msg = (
                        f"Растяжение {raw_stretch:.3f} выходит за безопасный коридор "
                        f"[{args.min_stretch:.2f}..{args.max_stretch:.2f}] (фраза {si}: "
                        f"дубль {sp1 - sp0:.2f} с -> слот {ob - oa:.2f} с). Расширьте слот до соседней паузы."
                    )
                    if not args.force:
                        sys.exit("Ошибка: " + msg + " (или добавьте --force)")
                    print("ВНИМАНИЕ: " + msg)

                f = float(np.clip(raw_stretch, args.min_stretch, args.max_stretch)) if not args.force else raw_stretch

                # Глушим исходную речь слота и прилегающие тихие хвосты глухих согласных ниже порога паузы
                e0, e1 = int(oa * 100), min(len(env), int(ob * 100))
                k0 = e0
                while k0 > 0 and e0 - k0 < 15 and env[k0 - 1] < thr:
                    k0 -= 1
                k1 = e1
                while k1 < len(env) and k1 - e1 < 25 and env[k1] < thr:
                    k1 += 1
                z0 = max(int(k0 * SR / 100) - fade, 0)
                z1 = min(int(k1 * SR / 100) + fade, len(out))
                if z1 - z0 > 2 * fade:
                    out[z0 : z0 + fade] *= 1.0 - ramp
                    out[z0 + fade : z1 - fade] = 0.0
                    out[z1 - fade : z1] *= ramp

                seg, _ = stretch_audio(tts[int(pa * SR) : int(pb * SR)], (pb - pa) * f, tmp_dir)
                seg = seg * gain
                if len(seg) > fade:
                    seg[:fade] *= ramp
                    seg[-fade:] *= ramp[::-1]
                p0 = max(int((oa - (sp0 - pa) * f) * SR), 0)
                seg = seg[: max(0, len(out) - p0)]
                out[p0 : p0 + len(seg)] += seg

                log.append(
                    {
                        "sentence": txt,
                        "tts": [round(sp0, 2), round(sp1, 2)],
                        "orig": [round(oa, 2), round(ob, 2)],
                        "stretch": round(f, 3),
                        "gain": round(gain, 2),
                    }
                )

        save_wav16(args.out_wav, out)
        Path(args.out_wav + ".log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        for item in log:
            print(
                f"{item['sentence'][:34]:36s} дубль {item['tts'][0]:6.2f}-{item['tts'][1]:6.2f} "
                f"-> слот {item['orig'][0]:6.2f}-{item['orig'][1]:6.2f} | stretch={item['stretch']:.3f} | gain={item['gain']}"
            )
        print(f"Сохранено: {args.out_wav} (длина {len(out) / SR:.2f} с, пик {float(np.abs(out).max()):.3f})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
