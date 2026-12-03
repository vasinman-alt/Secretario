#!/usr/bin/env python3
from __future__ import annotations

import argparse
import array
import math
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_test_wav(
    path: Path,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    freq: float = 440.0,
) -> None:
    n_samples = int(duration_sec * sample_rate)
    samples = array.array("h")

    for i in range(n_samples):
        if freq <= 0:
            value = 0
        else:
            value = int(32767 * 0.2 * math.sin(2 * math.pi * freq * i / sample_rate))

        samples.append(value)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def get_config():
    try:
        from core.config import load_config_safe

        return load_config_safe(ROOT / "config.json")
    except Exception:
        return {
            "audio": {
                "sample_rate": 16000,
            },
            "asr": {
                "backend": "gigaam",
                "model": "gigaam",
                "device": "cpu",
                "download_root": "models/asr",
            },
        }


def test_import() -> bool:
    try:
        import core.gigaam  # noqa: F401

        print("[OK] core.gigaam imported")
        return True
    except Exception as exc:
        print(f"[FAIL] core.gigaam import: {exc}")
        return False


def test_service_creation() -> bool:
    try:
        from core.gigaam import GigaAMService

        config = get_config()
        service = GigaAMService(config)

        assert service.sample_rate > 0
        assert service.model_name

        print(f"[OK] GigaAMService created, model={service.model_name}, sr={service.sample_rate}")
        return True
    except Exception as exc:
        print(f"[FAIL] GigaAMService creation: {exc}")
        return False


def test_audio_loader() -> bool:
    try:
        from core.gigaam import load_audio

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "test_tone.wav"
            make_test_wav(tmp_path, duration_sec=1.0, sample_rate=16000, freq=440.0)

            audio, sample_rate, channels, duration_sec = load_audio(tmp_path, sample_rate=16000)

            assert audio.ndim == 1
            assert audio.dtype == "float32"
            assert sample_rate == 16000
            assert channels >= 1
            assert abs(len(audio) - 16000) < 3200

            print(
                "[OK] audio loader: "
                f"samples={len(audio)}, "
                f"sr={sample_rate}, "
                f"channels={channels}, "
                f"duration={duration_sec:.2f}s"
            )
            return True

    except Exception as exc:
        print(f"[FAIL] audio loader: {exc}")
        return False


def test_model_inference(audio_file: str | None) -> bool:
    try:
        from core.gigaam import GigaAMService

        config = get_config()
        service = GigaAMService(config)

        if audio_file:
            source = Path(audio_file)
            if not source.exists():
                print(f"[FAIL] audio file not found: {source}")
                return False
        else:
            tmp_path = Path(tempfile.gettempdir()) / "secretario_gigaam_test.wav"
            make_test_wav(tmp_path, duration_sec=1.0, sample_rate=16000, freq=0.0)
            source = tmp_path

        result = service.transcribe(source)

        text = result.text or ""
        duration = result.duration_sec

        print("[OK] GigaAM inference finished")
        print(f"     duration_sec={duration:.2f}")
        print(f"     text_len={len(text)}")
        print(f"     words={len(result.words)}")

        if text:
            preview = text[:200].replace("\n", " ")
            print(f"     text_preview={preview!r}")

        return True

    except Exception as exc:
        print(f"[FAIL] GigaAM inference: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test for GigaAM ASR")
    parser.add_argument("--file", help="audio file to test, e.g. call.m4a")
    parser.add_argument(
        "--with-model",
        action="store_true",
        help="run real model inference; requires local GigaAM model",
    )

    args = parser.parse_args()

    ok = True

    ok = test_import() and ok
    ok = test_service_creation() and ok
    ok = test_audio_loader() and ok

    if args.with_model:
        ok = test_model_inference(args.file) and ok
    else:
        print("[SKIP] model inference disabled; use --with-model to test real ASR")

    if ok:
        print("SUCCESS")
        return 0

    print("FAILURE")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())