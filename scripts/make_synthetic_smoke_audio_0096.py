#!/usr/bin/env python3
"""Create the deterministic one-second synthetic signal used in audit 0096."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/vietasr-smoke-1s.wav"))
    args = parser.parse_args()

    sample_rate = 16_000
    rng = np.random.default_rng(20261130)
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    waveform = 0.08 * np.sin(2 * np.pi * 220 * time)
    waveform += 0.01 * rng.normal(size=sample_rate).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, waveform, sample_rate, subtype="PCM_16")
    print(f"Wrote synthetic smoke signal: {args.output} ({sample_rate} Hz, 1.0 s)")


if __name__ == "__main__":
    main()
