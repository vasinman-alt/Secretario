#!/usr/bin/env python3
r"""
Calibrate ECAPA thresholds on a real call.

Usage:
    python scripts/calibrate_speaker_id.py "C:/path/to/call.mp3"
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def two_means_split(values):
    """1D 2-means: returns (low_center, high_center, split_point)."""
    if len(values) < 4:
        return None

    lo, hi = min(values), max(values)

    if hi - lo < 1e-6:
        return None

    c0, c1 = lo, hi

    for _ in range(100):
        g0, g1 = [], []

        for v in values:
            if abs(v - c0) <= abs(v - c1):
                g0.append(v)
            else:
                g1.append(v)

        if not g0 or not g1:
            return None

        n0, n1 = sum(g0) / len(g0), sum(g1) / len(g1)

        if abs(n0 - c0) < 1e-6 and abs(n1 - c1) < 1e-6:
            break

        c0, c1 = n0, n1

    return c0, c1, (c0 + c1) / 2.0


def percentile(sorted_values, pct: float) -> float:
    if not sorted_values:
        return 0.0

    pos = (len(sorted_values) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low

    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def print_histogram(values, bins_count: int = 20) -> None:
    lo = min(values)
    hi = max(values)

    if hi - lo < 1e-6:
        print(f"  Все значения одинаковые: {lo:.3f}")
        return

    width = (hi - lo) / bins_count
    bins = [0] * bins_count

    for v in values:
        idx = int((v - lo) / width)
        idx = max(0, min(bins_count - 1, idx))
        bins[idx] += 1

    peak = max(bins) or 1

    for i, count in enumerate(bins):
        left = lo + i * width
        right = left + width
        bar = "#" * int(40 * count / peak)
        print(f"  {left:+.3f} .. {right:+.3f} | {count:4d} {bar}")


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/calibrate_speaker_id.py <audio_file>")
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

    if not manager.ensure_enrollment():
        print("FAIL: no enrollment profile loaded")
        return 1

    speaker = manager.speaker_id()

    print(f"Loading {audio_path.name} ...", flush=True)
    audio, sr, channels, duration = load_audio(audio_path, sample_rate=16000)
    print(f"Audio: {duration:.1f}s")

    vad = manager.vad().segment(audio, sr)
    print(f"VAD segments: {len(vad)}")

    if not vad:
        print("FAIL: no speech")
        return 1

    t0 = time.time()
    scores = speaker.similarity_scores(audio, sr, vad)
    print(f"Scored in {time.time() - t0:.1f}s\n")

    durations = [
        float(getattr(s, "end", 0.0)) - float(getattr(s, "start", 0.0))
        for s in vad
    ]

    very_short = sum(1 for d in durations if d < 0.3)
    short = sum(1 for d in durations if 0.3 <= d < 1.0)
    normal = sum(1 for d in durations if d >= 1.0)

    print("--- Длительности сегментов ---")
    print(f"  < 0.3 c (без эмбеддинга) : {very_short}")
    print(f"  0.3-1.0 c (короткие)     : {short}")
    print(f"  >= 1.0 c                 : {normal}")

    valid = [s for s in scores if s is not None]

    if not valid:
        print("FAIL: no scored segments")
        return 1

    ordered = sorted(valid)

    print(f"\n--- Сходства ({len(valid)} сегментов) ---")
    print(f"  min={ordered[0]:.3f}  max={ordered[-1]:.3f}  mean={sum(valid)/len(valid):.3f}")

    print("\n--- Перцентили ---")
    for pct in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
        print(f"  p{int(pct * 100):02d} = {percentile(ordered, pct):+.3f}")

    short_sims = [
        scores[i] for i in range(len(scores))
        if scores[i] is not None and durations[i] < 1.0
    ]
    long_sims = [
        scores[i] for i in range(len(scores))
        if scores[i] is not None and durations[i] >= 1.0
    ]

    if short_sims and long_sims:
        print("\n--- Короткие vs длинные ---")
        print(f"  короткие (<1.0 c): n={len(short_sims)}, mean={sum(short_sims)/len(short_sims):+.3f}")
        print(f"  длинные (>=1.0 c): n={len(long_sims)}, mean={sum(long_sims)/len(long_sims):+.3f}")

    print("\n--- Гистограмма (по фактическому диапазону) ---")
    print_histogram(valid)

    split = two_means_split(valid)

    print("\n--- Кластеры (2-means) ---")

    if split:
        c0, c1, mid = split
        n0 = sum(1 for v in valid if abs(v - c0) <= abs(v - c1))
        n1 = len(valid) - n0

        print(f"  'Собеседник' центр : {c0:+.3f}  (n={n0})")
        print(f"  'Оператор'   центр : {c1:+.3f}  (n={n1})")
        print(f"  Разделяющая точка  : {mid:+.3f}")
    else:
        mid = None
        print("  Распределение не разделяется на два кластера.")

    print("\n--- Подбор порогов ---")
    print("  (для коротких сегментов зона неопределённости шире на margin)")

    for candidate in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        hi_th = candidate + 0.05
        lo_th = candidate - 0.05

        op = sum(1 for s in valid if s >= hi_th)
        gu = sum(1 for s in valid if s <= lo_th)
        un = len(valid) - op - gu

        mark = "  <-- 2-means" if mid is not None and abs(candidate - mid) < 0.025 else ""

        print(
            f"  match={hi_th:.2f} guest={lo_th:.2f} -> "
            f"Оператор {op:3d} | Собеседник {gu:3d} | Неопределённо {un:3d}{mark}"
        )

    if mid is not None:
        print("\n--- Рекомендация для config.json ---")
        print('  "speaker_id": {')
        print(f'    "match_threshold": {mid + 0.05:.2f},')
        print(f'    "uncertain_threshold": {mid - 0.05:.2f},')
        print('    "min_embedding_duration_s": 0.3,')
        print('    "short_segment_duration_s": 1.0,')
        print('    "short_segment_margin": 0.05,')
        print('    "smoothing_max_gap_s": 2.0')
        print("  }")

    out_dir = ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"speaker_scores_{audio_path.stem}.csv"

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "start", "end", "duration", "similarity"])

        for i, seg in enumerate(vad):
            start = float(getattr(seg, "start", 0.0))
            end = float(getattr(seg, "end", 0.0))
            sim = scores[i]

            writer.writerow([
                i,
                f"{start:.3f}",
                f"{end:.3f}",
                f"{end - start:.3f}",
                "" if sim is None else f"{sim:.4f}",
            ])

    print(f"\nCSV: {csv_path}")

    manager.unload_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())