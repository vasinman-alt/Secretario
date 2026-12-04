#!/usr/bin/env python3
"""
End-to-end pipeline runner without UI.

Usage:
    python -u scripts/run_call.py call.mp3 --no-analysis
    python -u scripts/run_call.py call.mp3 --enroll-from call.mp3 --enroll-start 240 --enroll-end 252
    python -u scripts/run_call.py call.mp3
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

import argparse
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ConsoleProgress:
    def __init__(self):
        self._t0 = time.time()

    def _ts(self) -> str:
        return f"{time.time() - self._t0:7.1f}s"

    def stage(self, stage: str, value: float, message: str = "") -> None:
        if value >= 0:
            print(f"[{self._ts()}] [{stage:10s} {value * 100:5.1f}%] {message}", flush=True)
        else:
            print(f"[{self._ts()}] [{stage:10s}] {message}", flush=True)

    def log(self, message: str) -> None:
        print(f"[{self._ts()}]     {message}", flush=True)

    def cancelled(self) -> bool:
        return False


def _print_stats(result) -> None:
    speaker_results = (
        getattr(result, "speaker_results", None)
        or getattr(result, "speaker_id_results", None)
        or []
    )

    if speaker_results:
        labels = Counter(str(getattr(r, "label", "?")) for r in speaker_results)
        print("--- Метки говорящих ---", flush=True)
        for label, count in labels.most_common():
            print(f"  {label:15s} {count}", flush=True)

    stitched_text = getattr(result, "stitched_text", "") or ""

    if stitched_text:
        preview = stitched_text[:400].replace("\n", " | ")
        print(f"--- Превью стенограммы ---\n{preview}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Secretario pipeline runner")
    parser.add_argument("file", help="audio file to process")
    parser.add_argument("--no-analysis", action="store_true")
    parser.add_argument("--enroll-from", help="build voice enrollment from this file")
    parser.add_argument("--profile", default=None, help="enrollment profile name")
    parser.add_argument("--enroll-start", type=float, default=None)
    parser.add_argument("--enroll-end", type=float, default=None)
    args = parser.parse_args()

    audio_path = Path(args.file)

    if not audio_path.exists():
        print(f"File not found: {audio_path}", flush=True)
        return 1

    print(f"Python {sys.version.split()[0]} | {sys.executable}", flush=True)

    from core.config import load_config_safe
    from core.manager import ModelManager
    from core.services.conversation_service import ConversationService

    config = load_config_safe(ROOT / "config.json")
    manager = ModelManager(config)
    service = ConversationService(manager, config)
    progress = ConsoleProgress()

    t0 = time.time()

    try:
        if args.enroll_from:
            print(f"=== Building enrollment from {args.enroll_from} ===", flush=True)
            t_enroll = time.time()

            profile = manager.enrollment().build_profile(
                Path(args.enroll_from),
                profile_name=args.profile,
                progress=progress,
                start_s=args.enroll_start,
                end_s=args.enroll_end,
            )

            print(
                f"Enrollment ready: {profile.name} ({time.time() - t_enroll:.1f} sec)",
                flush=True,
            )

        print(f"=== Processing {audio_path.name} ===", flush=True)

        result = service.process(
            audio_path,
            progress=progress,
            run_analysis=not args.no_analysis,
        )

    except KeyboardInterrupt:
        print("Cancelled", flush=True)
        return 130
    except Exception as exc:
        print(f"FAILED: {exc}", flush=True)
        import traceback
        traceback.print_exc()
        return 1
    finally:
        manager.unload_all()

    elapsed = time.time() - t0

    print(flush=True)
    print(f"=== Done in {elapsed:.1f} sec ===", flush=True)
    print(f"Raw transcript : {getattr(result, 'transcript_path', None)}", flush=True)
    print(f"Stitched       : {getattr(result, 'stitched_path', None)}", flush=True)
    print(f"Analysis       : {getattr(result, 'analysis_path', None)}", flush=True)

    error = getattr(result, "error", None)

    if error:
        print(f"Note: {error}", flush=True)

    _print_stats(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())