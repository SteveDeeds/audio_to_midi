"""Cancellable, read-only instrument extraction using an immutable note snapshot."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter, sleep
from typing import Callable

from audio_to_midi.domain import NoteStore, Project, SUPPORTED_ROLES, Track
from audio_to_midi.pipeline import _check_cancel, _run_process
from audio_to_midi.storage import save_project

ROLES = SUPPORTED_ROLES
MIN_FREE_BYTES = 1024 ** 3


@dataclass(frozen=True)
class InstrumentExport:
    directory: Path
    preset: Path
    archive: Path
    seconds: float
    cache_hits: int
    samples: int = 12
    training_notes: int = 0
    excluded_notes: int = 0


def eligibility(track: Track | None) -> str:
    if track is None or track.role not in ROLES:
        return "Choose a stem track first."
    if not track.audio_path or not Path(track.audio_path).is_file():
        return "The selected stem audio is missing."
    if not track.notes.resolved():
        return "Transcribe or import notes first; extraction uses the currently resolved notes."
    return ""


def _publish(
    staging: Path, output: Path, cancel: Callable[[], bool] | None,
    progress: Callable[[str], None] | None,
) -> None:
    for attempt in range(20):
        _check_cancel(cancel)
        try:
            staging.rename(output)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or output.exists() or attempt == 19:
                raise
            if progress:
                progress("Windows is holding the export folder; retrying publication...")
            sleep(.25)


def extract_instrument(
    project: Project, track_id: str, output: Path, *,
    project_folder: Path | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> InstrumentExport:
    started = perf_counter()
    _check_cancel(cancel)
    track = project.track(track_id)
    reason = eligibility(track)
    if reason:
        raise ValueError(reason)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new instrument output folder; existing exports are never overwritten.")
    if not output.parent.is_dir():
        raise ValueError("Choose an existing output parent folder.")
    source = Path(track.audio_path).resolve()
    if output.is_relative_to(source.parent) or (
        project_folder is not None and output.is_relative_to(Path(project_folder).resolve())
    ):
        raise ValueError("Choose an output folder outside the source project and media directory.")
    if shutil.disk_usage(output.parent).free < MIN_FREE_BYTES:
        raise OSError("Instrument extraction needs at least 1 GiB of free disk space.")
    snapshot = replace(
        project, tracks=[replace(track, notes=NoteStore(authored=track.notes.resolved()))],
        mix_path=None, chords=[], stages={},
    )
    cache = output.parent / ".instrument-render-cache"
    with tempfile.TemporaryDirectory(prefix=".instrument-", dir=output.parent) as temporary:
        work = Path(temporary)
        save_project(snapshot, work / "snapshot")
        staging = work / "export"
        root = str(Path(__file__).resolve().parents[1])
        env = {
            **os.environ, "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])),
        }
        _run_process(
            [sys.executable, "-X", "utf8", "-m", "audio_to_midi.instrument_worker",
             str(work / "snapshot"), str(staging), str(cache)],
            cancel=cancel, progress=progress, name="Instrument extraction", env=env,
        )
        _check_cancel(cancel)
        timings = json.loads((staging / "timings.json").read_text(encoding="utf-8"))
        name = track.role.title()
        preset = staging / "Instrument" / f"{name}.dspreset"
        archive = staging / f"{name}-Instrument.zip"
        if not preset.is_file() or not archive.is_file() or timings["samples"] < 1:
            raise RuntimeError("Instrument worker did not produce a complete validated export.")
        timings["process_seconds_before_publication"] = perf_counter() - started
        (staging / "timings.json").write_text(
            json.dumps(timings, indent=2, allow_nan=False), encoding="utf-8",
        )
        _publish(staging, output, cancel, progress)
    return InstrumentExport(
        output, output / "Instrument" / f"{name}.dspreset",
        output / f"{name}-Instrument.zip", perf_counter() - started, timings["cache_hits"],
        timings["samples"], timings["training_notes"], timings["excluded_notes"],
    )
