"""Run the Audio to MIDI project editor or its headless project commands."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Audio to MIDI project editor")
    commands = root.add_subparsers(dest="command")
    commands.add_parser("doctor", help="Inspect environment without installing or downloading models")
    create = commands.add_parser("create", help="Create a project with a constant tempo")
    create.add_argument("folder", type=Path)
    create.add_argument("--name", default="Untitled")
    create.add_argument("--bpm", type=float, required=True, help="Quarter notes per minute")
    create.add_argument("--meter", default="4/4")
    create.add_argument("--grid", default="1/4", help="Quarter-note units; 1/6 = sixteenth triplets")
    create.add_argument("--offset", type=float, default=0, help="Shared downbeat in audio seconds")
    create.add_argument("--key", default="")
    create.add_argument("--mix", type=Path)
    stem = commands.add_parser("add-stem", help="Import a role-assigned stem aligned to the mix")
    stem.add_argument("folder", type=Path)
    stem.add_argument("role", choices=["bass", "vocals", "piano", "guitar", "drums", "other", "mix"])
    stem.add_argument("audio", type=Path)
    stem.add_argument("--model")
    stem.add_argument("--name", default="", help="Display name; repeated instrument types are allowed")
    midi = commands.add_parser("import-midi", help="Import starting MIDI into a stem or chords")
    midi.add_argument("folder", type=Path)
    midi.add_argument("role")
    midi.add_argument("midi", type=Path)
    analyze = commands.add_parser("transcribe", help="Transcribe a whole stem with an approved backend")
    analyze.add_argument("folder", type=Path)
    analyze.add_argument("role")
    analyze.add_argument("--start", type=Fraction, default=Fraction(0))
    analyze.add_argument("--end", type=Fraction)
    analyze.add_argument("--source", choices=["stem", "mix"], help="YourMT3+ input provenance; mix output is program-filtered")
    analyze.add_argument("--accept-noncommercial", action="store_true", help="Acknowledge ADTOF/MADMoM non-commercial weights")
    analyze.add_argument("--accept-checkpoint-terms", action="store_true", help="Acknowledge piano-HR terms and possible checkpoint download")
    commands.add_parser("gui", help="Open the project editor").add_argument("folder", type=Path, nargs="?")
    commands.add_parser("info").add_argument("folder", type=Path)
    chords = commands.add_parser("chords", help="Detect chords from the stems or the mix")
    chords.add_argument("folder", type=Path)
    chords.add_argument("--model", choices=["template", "btc"], default="template",
                        help="template: built-in chord templates; btc: BTC transformer (downloads ~12 MB once)")
    export = commands.add_parser("export", help="Export resolved tracks plus chords with tempo and meter")
    export.add_argument("folder", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--allow-partial", action="store_true")
    from audio_to_midi.musicxml import QUANTIZATIONS

    export.add_argument(
        "--quantization", type=Fraction, default=Fraction(1, 4),
        choices=[step for _, step in QUANTIZATIONS],
        help="MusicXML only, in quarter-note units: 1/4 = sixteenths (default), "
             "1/3 = eighth triplets, 1/6 = sixteenth triplets",
    )
    export.add_argument("--role", help="Track ID, unique name/type, or chords; default is every track plus chords. "
                        "Output .mid is MIDI; .musicxml/.xml/.mxl is a MuseScore-ready score")
    separate = commands.add_parser(
        "separate", help="Demucs htdemucs_6s separation of the full mix (installs/downloads on first use)",
    )
    separate.add_argument("mix", type=Path)
    separate.add_argument("artifacts", type=Path)
    separate.add_argument("--new-revision", action="store_true")
    separate.add_argument("--project", type=Path, help="Import all six outputs into an empty project")
    lyrics = commands.add_parser("lyrics", help="Local word recognition and/or supplied-lyrics timing on a vocal stem")
    lyrics.add_argument("audio", type=Path)
    lyrics.add_argument("output", type=Path, help="New JSON file; existing files are not overwritten")
    lyrics.add_argument("--lyrics", type=Path, help="UTF-8 known lyrics to align, not recognition hints")
    lyrics.add_argument("--transcribe", action="store_true", help="Also recognize words independently of supplied lyrics")
    lyrics.add_argument("--model", default="base.en", help="Whisper checkpoint (default: base.en; small.en is slower)")
    lyrics.add_argument("--language", default="en")
    return root


def _track_for_role(project, role):
    by_id = [t for t in project.tracks if t.id == role]
    matches = by_id or [t for t in project.tracks if t.name == role]
    matches = matches or [t for t in project.tracks if t.role == role]
    if not matches:
        raise ValueError(f"Project has no {role} track.")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous track {role!r}; use a track ID from the info command.")
    return matches[0]


def main(argv: list[str] | None = None) -> int:
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.command == "doctor":
            import json
            from audio_to_midi.environment import inspect_environment

            report = inspect_environment()
            print(json.dumps(report, indent=2))
            return 0 if report["base_ready"] else 1
        if args.command == "lyrics":
            from audio_to_midi.lyrics import analyze_lyrics, save_analysis

            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            result = analyze_lyrics(
                args.audio, lyrics_path=args.lyrics, transcribe=args.transcribe,
                model_name=args.model, language=args.language,
            )
            save_analysis(result, args.output)
            print(f"Saved word estimates to {args.output}")
            return 0
        if args.command in (None, "gui"):
            import sys
            from PySide6.QtWidgets import QApplication
            from audio_to_midi.ui import ProjectWindow
            from audio_to_midi.spectrogram import warm_up
            from audio_to_midi.storage import load_project

            warm_up()
            app = QApplication(sys.argv[:1])
            app.setApplicationName("Audio to MIDI")
            window = ProjectWindow()
            if getattr(args, "folder", None):
                window.project = load_project(args.folder)
                window.folder = args.folder
                window._reset_state()
            window.show()
            return app.exec()
        from audio_to_midi.domain import Project
        from audio_to_midi.timebase import Grid
        from audio_to_midi.storage import load_project, save_project
        from audio_to_midi.application import (
            add_stem, analyze_harmony, complete, publish, token, track_end,
            TranscriptionService,
        )
        from audio_to_midi.adapters import MODELS, normalize_key
        from audio_to_midi.midi import export_midi, import_notes

        if args.command == "separate":
            from audio_to_midi.pipeline import ArtifactStore, separate_mix

            if args.project:
                project = load_project(args.project)
                if project.tracks or project.chords:
                    raise ValueError("Import separation into an empty project to preserve existing edits.")
            store = ArtifactStore(args.artifacts)
            revision = separate_mix(store, args.mix, force_new_revision=args.new_revision, progress=print)
            if args.project:
                project.mix_path = project.mix_path or str(args.mix.resolve(strict=True))
                for role in ("drums", "bass", "vocals", "piano", "guitar", "other"):
                    add_stem(project, store.output(revision, role), role)
                project.stages["preparation"] = {"directory": str(store.root), "separation_revision": revision["id"]}
                save_project(project, args.project)
            print(f"Separation revision: {revision['id']}")
            return 0
        if args.command == "create":
            if (args.folder / "project.json").exists():
                raise ValueError("A project already exists in that folder.")
            numerator, denominator = [int(value) for value in args.meter.split("/")]
            project = Project.create(args.name, Grid(
                args.bpm, numerator, denominator, Fraction(args.grid), args.offset,
            ))
            project.key = normalize_key(args.key)
            if args.mix:
                import soundfile as sf
                sf.info(args.mix)
                project.mix_path = str(args.mix.resolve(strict=True))
            save_project(project, args.folder)
            print(f"Created {project.name}")
            return 0
        project = load_project(args.folder)
        if args.command == "add-stem":
            track = add_stem(project, args.audio, args.role, name=args.name)
            if args.model:
                if args.model not in MODELS[args.role]:
                    raise ValueError(f"Invalid {args.role} model: {args.model}")
                track.model = args.model
            save_project(project, args.folder)
        elif args.command == "import-midi":
            from audio_to_midi.application import mark_project_edited
            mark_project_edited(project)
            if args.role == "chords":
                from core.midi_export import load_midi_notes
                from audio_to_midi.chords import notes_to_segments
                from audio_to_midi.domain import Note

                notes = [
                    Note(f"chord-import:{i}", Fraction(str(a * project.grid.bpm / 60)).limit_denominator(1000000),
                         Fraction(str(b * project.grid.bpm / 60)).limit_denominator(1000000), pitch, velocity, "imported")
                    for i, (a, b, pitch, velocity, _) in enumerate(load_midi_notes(str(args.midi)))
                ]
                project.chords = notes_to_segments(notes, project.grid)
            else:
                track = _track_for_role(project, args.role)
                import_notes(args.midi, project, track)
            save_project(project, args.folder)
        elif args.command == "transcribe":
            track = _track_for_role(project, args.role)
            from audio_to_midi.model_choices import MADMOM_COMBINATIONS
            from audio_to_midi.vocal_settings import VOCAL_MODELS
            if args.source:
                if track.model != "yourmt3":
                    raise ValueError("--source is only supported by YourMT3+.")
                if args.source == "mix" and not project.mix_path:
                    raise ValueError("Mix-derived YourMT3+ requires a full mix.")
                track.settings["inference_source"] = args.source
            if track.model == "adtof" and not args.accept_noncommercial:
                raise ValueError("ADTOF weights are non-commercial. Pass --accept-noncommercial to acknowledge.")
            if track.model in (*VOCAL_MODELS, *MADMOM_COMBINATIONS):
                if not args.accept_noncommercial:
                    raise ValueError("MADMoM onset weights are non-commercial. Pass --accept-noncommercial to acknowledge.")
                track.settings["madmom_license_acknowledged"] = True
            if track.model == "piano_hr" and not args.accept_checkpoint_terms:
                raise ValueError("Review piano-HR checkpoint terms, then use --accept-checkpoint-terms to allow loading/downloading.")
            if args.accept_noncommercial or args.accept_checkpoint_terms:
                track.settings["license_acknowledged"] = True
            from audio_to_midi import provision

            provision.ensure(track.model, progress=print)
            end = args.end if args.end is not None else track_end(project, track)
            result_token = token(project, track)
            result = TranscriptionService().predict(project, track, args.start, end, report=print)
            if not publish(project, result_token, result):
                raise RuntimeError("Prediction became stale before publication.")
            save_project(project, args.folder)
            print(f"Analyzed {track.role}: {len(result.notes)} proposals; edits preserved")
        elif args.command == "chords":
            if project.chords:
                raise ValueError("Chord data already exists. Preserve it before requesting a replacement.")
            if args.model == "btc":
                from audio_to_midi import provision

                provision.ensure("btc", print)
            project.key, project.chords = analyze_harmony(project, model=args.model)
            save_project(project, args.folder)
        elif args.command == "export":
            selected = project.tracks if args.role is None else (
                [] if args.role == "chords" else [_track_for_role(project, args.role)]
            )
            if args.role == "chords" and not project.chords:
                raise ValueError("Project has no chords.")
            incomplete = [t.role for t in selected if not complete(project, t)]
            if incomplete and not args.allow_partial:
                raise ValueError(f"Unprocessed or stale tracks: {', '.join(incomplete)}. Transcribe or use --allow-partial.")
            if args.output.suffix.lower() in (".musicxml", ".xml", ".mxl"):
                from audio_to_midi.midi import export_musicxml
                export_musicxml(
                    project, args.output, selected, include_chords=args.role in (None, "chords"),
                    quantization=args.quantization,
                )
                print(f"{'PARTIAL' if incomplete else 'Complete'} MusicXML: {args.output}")
                return 0
            export_midi(project, args.output, selected, include_chords=args.role in (None, "chords"))
            print(f"{'PARTIAL' if incomplete else 'Complete'} MIDI: {args.output}")
        elif args.command == "info":
            print(f"{project.name}: {project.grid.bpm} quarter BPM, {project.grid.numerator}/{project.grid.denominator}")
            for track in project.tracks:
                print(f"  {track.id}  {track.label} ({track.role}): {track.model or 'harmony only'}, {len(track.notes.resolved())} notes, "
                      f"{'complete' if complete(project, track) else 'partial/unprocessed'}")
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, StopIteration) as exc:
        root.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
