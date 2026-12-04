#!/usr/bin/env python3
r"""
Diagnose enrollment -> ECAPA -> speaker ID chain.

Usage:
    python scripts/diagnose_speaker_id.py "C:/path/to/call.mp3"
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/diagnose_speaker_id.py <audio_file>")
        return 1

    audio_path = Path(sys.argv[1])

    if not audio_path.exists():
        print(f"File not found: {audio_path}")
        return 1

    from core.config import load_config_safe
    from core.manager import ModelManager
    from core.gigaam import load_audio

    config = load_config_safe(ROOT / "config.json")
    manager = ModelManager(config)

    enrollment = manager.enrollment()
    print(f"Enrollment dir : {enrollment._dir}")
    print(f"Profiles       : {enrollment.list_profiles()}")
    print(f"Has 'owner'    : {enrollment.has_profile()}")

    applied = manager.ensure_enrollment()
    print(f"ensure_enrollment() -> {applied}")

    speaker = manager.speaker_id()
    print(f"ECAPA has_enrollment() -> {speaker.has_enrollment()}")

    if not speaker.has_enrollment():
        print("FAIL: enrollment was not applied to ECAPA")
        return 1

    emb = getattr(speaker, "_enrollment_embedding", None)

    if emb is not None:
        import numpy as np

        print(f"Enrollment embedding dim={len(emb)}, norm={float(np.linalg.norm(emb)):.4f}")

    print(f"\nLoading audio: {audio_path.name}")
    audio, sr, channels, duration = load_audio(audio_path, sample_rate=16000)
    print(f"Audio: {duration:.1f}s, {sr} Hz, channels={channels}")

    vad = manager.vad().segment(audio, sr)
    print(f"VAD segments: {len(vad)}")

    if not vad:
        print("FAIL: no speech segments")
        return 1

    sample = vad[:10]
    print(f"\nRunning ECAPA on first {len(sample)} segments...")

    try:
        results = speaker.identify(audio, sr, sample)
    except Exception:
        print("FAIL: ECAPA identify raised:")
        traceback.print_exc()
        return 1

    for i, r in enumerate(results):
        label = getattr(r, "label", "?")
        conf = float(getattr(r, "confidence", 0.0))
        uncertain = getattr(r, "is_uncertain", "?")
        seg_dur = float(getattr(sample[i], "end", 0.0)) - float(getattr(sample[i], "start", 0.0))
        print(f"  [{i}] {label:15s} sim={conf:.3f} dur={seg_dur:.2f}s uncertain={uncertain}")

    confident = sum(1 for r in results if not getattr(r, "is_uncertain", True))
    print(f"\nConfident: {confident}/{len(results)}")

    manager.unload_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())