"""Prepare independent audio files for the project's shared sample timeline."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def aligned_audio(path: Path, rate: int, frames: int, offset_seconds: float) -> np.ndarray:
    """Resample and place audio on a fixed timeline without changing its speed."""
    data, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(data):
        raise ValueError(f"Empty audio file: {path}")
    if not np.isfinite(data).all() or not np.isfinite(offset_seconds):
        raise ValueError(f"Audio and alignment offset must be finite: {path}")
    if source_rate != rate:
        divisor = gcd(rate, source_rate)
        data = resample_poly(data, rate // divisor, source_rate // divisor, axis=0)
    start = round(offset_seconds * rate)
    source_start, target_start = max(0, -start), max(0, start)
    count = min(len(data) - source_start, frames - target_start)
    if count <= 0:
        raise ValueError(f"The alignment places all of {path.name} outside the project.")
    result = np.zeros((frames, data.shape[1]), dtype=np.float32)
    result[target_start:target_start + count] = data[source_start:source_start + count]
    return result


def reference_frames(sources: list[tuple[Path, float]], rate: int) -> int:
    if not sources:
        raise ValueError("Choose at least one stem.")
    ends = []
    for path, offset in sources:
        info = sf.info(path)
        if info.frames <= 0 or not np.isfinite(offset):
            raise ValueError(f"Invalid audio or alignment offset: {path}")
        converted = (info.frames * rate + info.samplerate - 1) // info.samplerate
        ends.append(round(offset * rate) + converted)
    frames = max(ends)
    if frames <= 0:
        raise ValueError("The stems end before the project timeline starts.")
    return frames


def write_reference(paths: list[Path], destination: Path, rate: int, frames: int) -> None:
    """Write a conservative mono reference without modifying any stem."""
    if not paths:
        raise ValueError("Choose at least one stem.")
    with sf.SoundFile(destination, "w", samplerate=rate, channels=1, subtype="FLOAT") as output:
        readers = [sf.SoundFile(path) for path in paths]
        try:
            for start in range(0, frames, 65536):
                length = min(65536, frames - start)
                block = np.zeros(length, dtype=np.float32)
                for reader in readers:
                    chunk = reader.read(length, dtype="float32", always_2d=True)
                    if len(chunk) != length:
                        raise ValueError("Prepared stems do not share the reference length.")
                    block += chunk.mean(axis=1) / len(paths)
                output.write(block)
        finally:
            for reader in readers:
                reader.close()
