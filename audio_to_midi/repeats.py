"""Conservative, read-only proposals from corrected notes in acoustic repeats."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

from .adapters import Cancelled
from .domain import Note, Track
from .evidence_cache import EvidenceCache, checksum
from .similarity import block_similarity, extract_features, normalize_slices, slice_edges
from .timebase import Grid

MIN_SIMILARITY = .98


@dataclass(frozen=True)
class RepeatSuggestion:
    source_bar: int
    target_bar: int
    source_note: Note
    start: Fraction
    end: Fraction
    similarity: float


def suggest(
    track: Track, grid: Grid, features: dict[str, np.ndarray], rms: np.ndarray,
    first_bar: int, start: Fraction, end: Fraction,
    check: Callable[[], None] = lambda: None,
) -> list[RepeatSuggestion]:
    size = int(grid.bar_beats * 4)
    normalized = {k: normalize_slices(features[k], rms) for k in ("cqt", "mel")}
    matrices = [block_similarity(v, size) for v in normalized.values()]
    similarity = np.minimum(*matrices)
    bar_count = len(similarity)
    donors: dict[int, list[Note]] = {}
    for note in track.notes.authored:
        if note.source != "authored":
            continue
        bar = int(note.start // grid.bar_beats) + 1
        bar_start = (bar - 1) * grid.bar_beats
        if (note.end > bar_start + grid.bar_beats
                or (note.start * 4).denominator != 1 or (note.end * 4).denominator != 1):
            continue
        if first_bar <= bar < first_bar + bar_count:
            donors.setdefault(bar, []).append(note)
    resolved = track.notes.resolved()
    reviewed_onsets = [Fraction(row["beat"]) for row in track.training if row.get("domain") == "onset"]
    result = []
    for target in range(first_bar, first_bar + bar_count):
        check()
        a = (target - 1) * grid.bar_beats
        b = a + grid.bar_beats
        if a < start or b > end:
            continue
        if (any(n.start < b and a < n.end for n in track.notes.authored)
                or any(x < b and a < y for x, y, _ in track.notes.rejections)
                or any(a <= beat < b for beat in reviewed_onsets)):
            continue
        candidates: list[RepeatSuggestion] = []
        for donor, notes in donors.items():
            score = float(similarity[donor - first_bar, target - first_bar])
            if donor == target or score < MIN_SIMILARITY:
                continue
            shift = (target - donor) * grid.bar_beats
            for note in notes:
                mapped_start, mapped_end = note.start + shift, note.end + shift
                if any(n.start < mapped_end and mapped_start < n.end
                       and (n.pitch == note.pitch or track.role in ("bass", "vocals"))
                       for n in resolved):
                    continue
                local_start = int((note.start - (donor - 1) * grid.bar_beats) * 4)
                local_end = int((note.end - (donor - 1) * grid.bar_beats) * 4)
                source_slice = slice((donor - first_bar) * size + local_start,
                                     (donor - first_bar) * size + local_end)
                target_slice = slice((target - first_bar) * size + local_start,
                                     (target - first_bar) * size + local_end)
                local_score = min(float(np.sum(v[source_slice] * v[target_slice], axis=1).mean())
                                  for v in normalized.values())
                if local_score < MIN_SIMILARITY:
                    continue
                candidates.append(RepeatSuggestion(
                    donor, target, note, mapped_start, mapped_end, min(score, local_score),
                ))
        chosen: dict[tuple, RepeatSuggestion] = {}
        for candidate in candidates:
            if any(
                other.start < candidate.end and candidate.start < other.end
                and (other.source_note.pitch == candidate.source_note.pitch
                     or track.role in ("bass", "vocals"))
                and (other.start, other.end, other.source_note.pitch)
                != (candidate.start, candidate.end, candidate.source_note.pitch)
                for other in candidates
            ):
                continue
            key = (candidate.start, candidate.end, candidate.source_note.pitch)
            previous = chosen.get(key)
            if previous is None or candidate.similarity > previous.similarity:
                chosen[key] = candidate
        result.extend(chosen.values())
    return sorted(result, key=lambda s: (s.start, s.source_note.pitch, s.end))


def analyze(
    track: Track, grid: Grid, start: Fraction, end: Fraction,
    cancelled: Callable[[], bool] = lambda: False, cache: EvidenceCache | None = None,
) -> list[RepeatSuggestion]:
    if not track.audio_path or not any(n.source == "authored" for n in track.notes.authored):
        raise ValueError("Choose a track with audio and manually corrected or confirmed notes.")

    def check():
        if cancelled():
            raise Cancelled()

    check()
    path = Path(track.audio_path)
    info = sf.info(path)
    edges, first_bar = slice_edges(grid, min(info.duration, track.duration))
    cache = cache or EvidenceCache()
    audio_hash = checksum(path)
    descriptor = cache.descriptor(
        dict(sha256=audio_hash, sample_rate=info.samplerate, frames=info.frames),
        f"stem:{track.role}", dict(name="stem-ssm", version=1),
        dict(grid=asdict(grid), edges=edges.tolist()),
    )
    # Grid Fractions use an exact, JSON-safe representation in cache identities.
    descriptor["parameters"]["grid"]["subdivision"] = str(grid.subdivision)
    descriptor["parameters"]["grid"]["anchors"] = [[s, str(q)] for s, q in grid.anchors]

    def compute():
        values, rms = extract_features(path, edges, check)
        if checksum(path) != audio_hash:
            raise ValueError("Track audio changed during repeat analysis; try again.")
        return dict(**values, rms=rms)

    def validate(arrays):
        if set(arrays) != {"cqt", "mel", "rms"}:
            raise ValueError("Invalid SSM feature keys.")
        for key, shape in (("cqt", (len(edges) - 1, 96)), ("mel", (len(edges) - 1, 128)),
                           ("rms", (len(edges) - 1,))):
            values = arrays[key]
            if values.shape != shape or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid SSM {key} features.")

    arrays = cache.get(descriptor, compute, validate, cancelled)
    check()
    if checksum(path) != audio_hash:
        raise ValueError("Track audio changed during repeat analysis; try again.")
    return suggest(track, grid, arrays, arrays["rms"], first_bar, start, end, check)
