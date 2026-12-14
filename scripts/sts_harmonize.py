#!/usr/bin/env python3
"""Выравнивание тембра через ElevenLabs Speech-to-Speech и беспотерьный ремукс в MP4 (-14 LUFS).

Голый STS НЕ исправляет слова/ударения — он стирает стыки после вклейки TTS-заплатки
и приводит всю дорожку к единому голосу и студийной акустике.
При --slot-only START END --orig orig.wav забирает из STS только участок слота,
чтобы не портить чистые места при повторной правке.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_env as ce  # noqa: E402

SR = 48000


def build_multipart(fields: dict[str, str], file_field: str, file_path: Path, mime: str) -> tuple[bytes, str]:
    boundary = "----VSRBoundary" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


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


def splice_slot(base: np.ndarray, piece: np.ndarray, t0: float, t1: float, fade_s: float = 0.03) -> np.ndarray:
    a, b = max(0, int(t0 * SR)), min(len(base), int(t1 * SR))
    n = max(1, min(int(fade_s * SR), (b - a) // 3))
    seg = piece[: b - a]
    if len(seg) < b - a:
        seg = np.pad(seg, (0, b - a - len(seg)))
    out = base.copy()
    out[a:b] = seg
    r = np.linspace(0.0, 1.0, n)
    fi, fo = np.sin(r * np.pi / 2.0), np.cos(r * np.pi / 2.0)
    out[a : a + n] = base[a : a + n] * fo + seg[:n] * fi
    out[b - n : b] = seg[-n:] * fo + base[b - n : b] * fi
    return out


def two_pass_loudnorm(in_wav: str, out_wav: str, target_i: float = -14.0, target_tp: float = -1.0, target_lra: float = 11.0) -> None:
    """Двухпроходный EBU R128 loudnorm без пампинга на коротких роликах."""
    pass1 = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-i", in_wav,
            "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{[\s\S]*?\}", pass1.stderr[pass1.stderr.rfind("{"):] if "{" in pass1.stderr else "")
    if not m:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", in_wav, "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}", out_wav],
            check=True,
        )
        return
    stats = json.loads(m.group(0))
    filt = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", in_wav, "-af", filt, "-ar", str(SR), out_wav],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="ElevenLabs Speech-to-Speech + двухпроходный loudnorm и lossless remux.")
    ap.add_argument("--audio", required=True, help="Входная склеенная аудиодорожка (WAV/MP3)")
    ap.add_argument("--out", required=True, help="Путь для итогового WAV")
    ap.add_argument("--orig", help="Исходный WAV для режима --slot-only")
    ap.add_argument("--slot-only", nargs=2, type=float, metavar=("START", "END"), help="Взять из STS только слот START..END (±0.06 с)")
    ap.add_argument("--voice", help="ID голоса ElevenLabs (по умолчанию ELEVENLABS_VOICE_ID из .env)")
    ap.add_argument("--model", default="eleven_voice_changer_v2", help="STS модель (по умолчанию eleven_voice_changer_v2)")
    ap.add_argument("--stability", type=float, default=0.5, help="voice_settings.stability (0.5)")
    ap.add_argument("--similarity", type=float, default=0.9, help="voice_settings.similarity_boost (0.9)")
    ap.add_argument("--keep-noise", action="store_true", help="Не включать remove_background_noise=true")
    ap.add_argument("--video", help="Исходный MP4 для сборки без пережатия (-c:v copy)")
    ap.add_argument("--mux-out", help="Выходной MP4 (если указан --video)")
    ap.add_argument("--loudnorm", action="store_true", help="Выполнить 2-pass EBU R128 loudnorm (-14 LUFS)")
    args = ap.parse_args()

    if args.slot_only and not args.orig:
        sys.exit("Ошибка: режим --slot-only требует --orig <orig.wav>.")
    if args.mux_out and not args.video:
        sys.exit("Ошибка: --mux-out требует --video <orig.mp4>.")

    api_key = ce.require_env("ELEVENLABS_API_KEY")
    voice_id = (args.voice or "").strip() or ce.require_env("ELEVENLABS_VOICE_ID", "укажите ID голоса или передайте --voice")
    base_url = os.environ.get("ELEVENLABS_BASE_URL", ce.DEFAULT_ELEVENLABS_URL).rstrip("/")

    tmp_dir = tempfile.mkdtemp(prefix="vsr_sts_")
    try:
        in_wav = os.path.join(tmp_dir, "upload.wav")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", args.audio, "-ac", "1", "-ar", str(SR), in_wav],
            check=True,
        )
        fields = {
            "model_id": args.model,
            "voice_settings": json.dumps({
                "stability": args.stability,
                "similarity_boost": args.similarity,
                "style": 0.0,
                "use_speaker_boost": True,
            }),
            "remove_background_noise": "false" if args.keep_noise else "true",
        }
        body, ctype = build_multipart(fields, "audio", Path(in_wav), "audio/wav")
        req = urllib.request.Request(
            f"{base_url}/v1/speech-to-speech/{voice_id}?output_format=mp3_44100_128",
            data=body,
            headers={"xi-api-key": api_key, "Content-Type": ctype},
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                sts_bytes = resp.read()
        except urllib.error.HTTPError as e:
            sys.exit(f"HTTP {e.code}: {e.read()[:400].decode('utf-8', 'replace')}")

        sts_mp3 = os.path.join(tmp_dir, "sts.mp3")
        Path(sts_mp3).write_bytes(sts_bytes)
        sts_arr = load_mono(sts_mp3)

        if args.slot_only:
            orig_arr = load_mono(args.orig)
            m0 = max(0.0, args.slot_only[0] - 0.06)
            m1 = min(len(orig_arr) / SR, args.slot_only[1] + 0.06)
            a, b = int(m0 * SR), int(m1 * SR)
            piece = sts_arr[a:b]
            orig_slice = orig_arr[a:b]
            o_rms = float(np.sqrt(np.mean(orig_slice ** 2) + 1e-9))
            p_rms = float(np.sqrt(np.mean(piece ** 2) + 1e-9))
            piece = piece * (o_rms / p_rms)
            merged = splice_slot(orig_arr, piece, m0, m1, fade_s=0.03)
        else:
            merged = sts_arr

        raw_out = os.path.join(tmp_dir, "merged.wav")
        save_wav16(raw_out, merged)

        if args.loudnorm or args.mux_out:
            two_pass_loudnorm(raw_out, args.out)
        else:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw_out, args.out)
        print(f"Аудио готово: {args.out}")

        if args.video and args.mux_out:
            Path(args.mux_out).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-i", args.video, "-i", args.out,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", args.mux_out,
                ],
                check=True,
            )
            print(f"Видео собрано без пережатия: {args.mux_out}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
