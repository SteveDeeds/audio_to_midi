"""Durable local feedback events, independent of project saves and model caches."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from uuid import uuid4

import numpy as np

from .domain import Note, Project, Track
from .evidence_cache import checksum
from .song_feedback import CORE_FEATURES, features

SCHEMA = 1
ACTIONS = frozenset({"confirm", "add", "reject", "edit", "split", "join", "rest",
                     "onset", "clear", "undo", "redo", "drum_lanes"})


class FeedbackError(RuntimeError):
    """Capture/export failed; callers must explicitly notify the user."""


def feedback_directory() -> Path:
    if "ATM_FEEDBACK_DIR" in os.environ:
        if not os.environ["ATM_FEEDBACK_DIR"].strip():
            raise FeedbackError("ATM_FEEDBACK_DIR must not be empty")
        return Path(os.environ["ATM_FEEDBACK_DIR"]).expanduser().resolve()
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "audio-to-midi" / "feedback"
    return Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))) / "audio-to-midi" / "feedback"


def _json(value) -> str:
    def fraction(item):
        if isinstance(item, Fraction):
            return str(item)
        raise TypeError(f"Unsupported feedback value: {type(item).__name__}")
    return json.dumps(value, sort_keys=True, allow_nan=False, default=fraction)


def note_data(project: Project, note: Note) -> dict:
    return dict(id=note.id, start=str(note.start), end=str(note.end), pitch=note.pitch,
                velocity=note.velocity, source=note.source, confidence=note.confidence,
                start_seconds=project.grid.beat_to_seconds(note.start),
                end_seconds=project.grid.beat_to_seconds(note.end))


class FeedbackJournal:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else feedback_directory()
        self.path = self.root / "feedback.sqlite3"
        self.session_id = uuid4().hex
        self.epoch = ""
        self._audio_hashes = {}
        root = Path(__file__).resolve().parents[1]
        sources = ("audio_to_midi/feedback.py", "audio_to_midi/song_feedback.py", "audio_to_midi/ui.py",
                   "audio_to_midi/domain.py", "audio_to_midi/drum_features.py", "audio_to_midi/drum_lanes.py",
                   "audio_to_midi/drum_fingerprints.py", "audio_to_midi/velocity.py", "core/adtof_drums.py",
                   "audio_to_midi/adapters.py", "audio_to_midi/model_evidence.py",
                   "audio_to_midi/evidence_providers.py", "audio_to_midi/model_choices.py",
                   "core/poly_pitch.py", "core/mono_pitch.py", "core/spectral_support.py")
        self.code_sha256 = hashlib.sha256(b"".join(
            root.joinpath(*name.split("/")).read_bytes() for name in sources)).hexdigest()

    def new_epoch(self) -> str:
        self.epoch = uuid4().hex
        return self.epoch

    def _connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5)
        try:
            schema = connection.execute("PRAGMA user_version").fetchone()[0]
            if schema not in (0, SCHEMA):
                raise FeedbackError(f"Unsupported feedback database schema: {schema}")
            if schema == 0:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS events (sequence INTEGER PRIMARY KEY AUTOINCREMENT,"
                    "event_id TEXT UNIQUE NOT NULL, project_id TEXT NOT NULL,"
                    "track_id TEXT NOT NULL, payload TEXT NOT NULL)")
                connection.execute(f"PRAGMA user_version={SCHEMA}")
                connection.commit()
            return connection
        except (FeedbackError, sqlite3.Error):
            connection.close()
            raise

    def _audio(self, path: str) -> dict:
        stat = Path(path).stat()
        key = (path, stat.st_size, stat.st_mtime_ns)
        if key not in self._audio_hashes:
            value = checksum(Path(path))
            current = Path(path).stat()
            if (current.st_size, current.st_mtime_ns) != key[1:]:
                raise FeedbackError("Audio changed while recording feedback")
            self._audio_hashes[key] = value
        return {"sha256": self._audio_hashes[key], "bytes": stat.st_size}

    def context(self, project: Project, track: Track) -> dict:
        try:
            settings = {k: track.settings[k] for k in (
                "decoder_parameters", "inference_source", "feature_schema", "polyphony",
                "stable_pitch_changes", "vocal_parameters", "drum_lanes") if k in track.settings}
            identity = dict(audio=self._audio(track.audio_path), role=track.role,
                            model=track.model, settings=settings, grid=asdict(project.grid),
                            mix=self._audio(project.mix_path) if project.mix_path else None)
            packages = {}
            for package in ("numpy", "scipy", "librosa", "basic-pitch", "piano-transcription-inference",
                            "torch", "torchcrepe", "madmom", "torchfcpe", "scikit-learn", "threadpoolctl"):
                try:
                    packages[package] = {"status": "installed", "version": metadata.version(package)}
                except metadata.PackageNotFoundError:
                    packages[package] = {"status": "not_installed", "version": None}
            identity.update(packages=packages, code_sha256=self.code_sha256, capture_epoch=self.epoch)
            return dict(identity=identity, identity_sha256=hashlib.sha256(_json(identity).encode()).hexdigest(),
                        packages=packages, code_sha256=self.code_sha256,
                        provenance_scope="configuration_at_edit_not_original_checkpoint_publication",
                        proposal_scope="app_grid_notes", feature_schema=list(CORE_FEATURES))
        except (OSError, ValueError, TypeError) as exc:
            raise FeedbackError(f"Cannot identify feedback audio/configuration: {exc}") from exc

    def record(self, project: Project, track: Track, action: str, context: dict,
               before: list[Note], state: tuple, *, fields: tuple[str, ...] = (),
               region: tuple[Fraction, Fraction] | None = None, target: str | None = None) -> str:
        if action not in ACTIONS:
            raise FeedbackError(f"Unsupported feedback action: {action}")
        def sample(note):
            data = note_data(project, note)
            linked = None
            if data["confidence"] is None:
                same = [n for n in proposals if n["pitch"] == note.pitch
                        and abs(n["start_seconds"] - data["start_seconds"]) <= .05]
                if same:
                    linked = min(same, key=lambda n: abs(n["start_seconds"] - data["start_seconds"]))
                    data = linked.copy()
            if data["confidence"] is None:
                return dict(note=note_data(project, note), features=None,
                            feature_status="no_matching_prediction_confidence")
            feature = features(np.array([[data["start_seconds"], data["end_seconds"],
                                           data["pitch"], data["confidence"]]]), rows)[0].tolist()
            return dict(note=note_data(project, note), proposal=data, features=feature, feature_status="available")

        try:
            authored = state[0]
            after = [n for n in track.notes.authored if n not in authored]
            proposals = [note_data(project, n) for n in track.notes.generated if n.confidence is not None]
            rows = np.asarray([[n["start_seconds"], n["end_seconds"], n["pitch"], n["confidence"]]
                               for n in proposals], dtype=float).reshape(-1, 4)
            event_id = uuid4().hex
            payload = dict(
                schema=SCHEMA, id=event_id, session_id=self.session_id,
                timestamp=datetime.now(timezone.utc).isoformat(), project_id=project.id,
                track_id=track.id, action=action, context=context, fields=list(fields), target=target,
                before=[sample(n) for n in before],
                after=[sample(n) for n in after if n.id not in {old.id for old in authored}],
                authored_added=[note_data(project, n) for n in after],
                authored_removed=[note_data(project, n) for n in authored if n not in track.notes.authored],
                rejections_added=[[str(a), str(b), p] for a, b, p in track.notes.rejections if (a, b, p) not in state[1]],
                rejections_removed=[[str(a), str(b), p] for a, b, p in state[1] if (a, b, p) not in track.notes.rejections],
                region=[str(v) for v in region] if region else None,
                detection_level=track.notes.detection_level,
            )
            if action == "drum_lanes":
                payload["drum_lanes_before"] = context["identity"]["settings"].get("drum_lanes")
                payload["drum_lanes_after"] = track.settings.get("drum_lanes")
            with closing(self._connect()) as connection, connection:
                connection.execute("INSERT INTO events(event_id,project_id,track_id,payload) VALUES(?,?,?,?)",
                                   (event_id, project.id, track.id, _json(payload)))
            return event_id
        except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
            raise FeedbackError(f"Cannot persist feedback: {exc}") from exc

    def events(self, project_id: str, track_id: str | None = None) -> list[dict]:
        try:
            self.path.stat()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise FeedbackError(f"Cannot access feedback: {exc}") from exc
        try:
            query, args = "SELECT payload FROM events WHERE project_id=?", [project_id]
            if track_id is not None:
                query += " AND track_id=?"
                args.append(track_id)
            with closing(self._connect()) as connection:
                return [json.loads(row[0]) for row in connection.execute(query + " ORDER BY sequence", args)]
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise FeedbackError(f"Cannot read feedback: {exc}") from exc

    def examples(self, project_id: str, track_id: str, identity: str) -> list[dict]:
        events = self.events(project_id, track_id)
        active = {}
        for event in events:
            if event["action"] in ("undo", "redo"):
                if event["target"] is not None:
                    active[event["target"]] = event["action"] == "redo"
            else:
                active[event["id"]] = True
        aliases, samples, structural = {}, {}, set()
        for event in events:
            if not active.get(event["id"]):
                continue
            before, after = event["before"], event["after"]
            action = event["action"]
            if action == "clear":
                aliases.clear()
                samples.clear()
                structural.clear()
                continue
            if action in ("rest", "onset"):
                for note in event["authored_removed"]:
                    key = aliases.get(note["id"])
                    samples.pop(key, None)
            if action == "rest" and event["region"]:
                a, b = map(Fraction, event["region"])
                samples = {key: item for key, item in samples.items()
                           if not a <= Fraction(item["note"]["start"]) < b}
            if action == "onset" and "reject_onset" in event["fields"] and event["region"]:
                beat = Fraction(event["region"][0])
                samples = {key: item for key, item in samples.items()
                           if Fraction(item["note"]["start"]) != beat}
            for item in before:
                key = aliases.get(item["note"]["id"], (event["context"]["identity_sha256"], item["note"]["id"]))
                if action in ("split", "join"):
                    samples.pop(key, None)
                elif action == "reject" or (action == "edit" and "pitch" in event["fields"]):
                    if item["note"]["id"] in structural:
                        continue
                    if item["features"] is not None:
                        key = event["context"]["identity_sha256"], item["proposal"]["id"]
                        aliases[item["note"]["id"]] = key
                        samples[key] = dict(item, label=0, identity=event["context"]["identity_sha256"])
                    elif key in samples:
                        samples[key]["label"] = 0
            if action == "confirm":
                pairs = [
                    (old, new) for old in before for new in after
                    if all(old["note"][field] == new["note"][field] for field in ("start", "end", "pitch"))
                ]
            elif action == "edit" and "pitch" not in event["fields"]:
                pairs = [(before[0], n) for n in after] if before else []
            else:
                pairs = []
            for old, new in pairs:
                if old["note"]["id"] in structural:
                    structural.add(new["note"]["id"])
                    continue
                key = aliases.get(old["note"]["id"], (event["context"]["identity_sha256"], old["note"]["id"]))
                aliases[new["note"]["id"]] = key
                if action == "confirm" and old["features"] is not None:
                    samples[key] = dict(old, label=1, identity=event["context"]["identity_sha256"])
            if action in ("split", "join"):
                structural.update(n["id"] for n in event["authored_added"])
            if action == "add" or (action == "edit" and "pitch" in event["fields"]):
                for item in after:
                    if item["features"] is not None:
                        key = event["context"]["identity_sha256"], item.get("proposal", item["note"])["id"]
                        aliases[item["note"]["id"]] = key
                        samples[key] = dict(item, label=1, identity=event["context"]["identity_sha256"])
        result = []
        for sample in samples.values():
            if sample["identity"] == identity:
                data = sample.get("proposal", sample["note"])
                result.append(dict(data, features=sample["features"], label=sample["label"]))
        return result

    def export(self, project_id: str, destination: Path) -> int:
        events = self.events(project_id)
        pending = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                             prefix=".feedback-", suffix=".pending", delete=False) as stream:
                pending = Path(stream.name)
                for event in events:
                    stream.write(_json(event) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, destination)
            return len(events)
        except (OSError, TypeError, ValueError) as exc:
            raise FeedbackError(f"Cannot export feedback: {exc}") from exc
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
