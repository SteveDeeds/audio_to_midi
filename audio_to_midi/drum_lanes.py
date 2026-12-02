"""Per-track drum outputs, independent of the acoustic family used for learning."""

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from core.adtof_drums import drum_class

if TYPE_CHECKING:
    from .domain import Track


@dataclass(frozen=True)
class DrumLane:
    id: str
    name: str
    pitch: int
    family: int | None
    source_pitch: int | None

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("A drum lane needs a stable ID")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A drum lane needs a name")
        if type(self.pitch) is not int or not 0 <= self.pitch <= 127:
            raise ValueError("Drum MIDI notes must be integers from 0 to 127")
        if self.family is not None and (type(self.family) is not int or not 0 <= self.family < 5):
            raise ValueError("Invalid drum learning family")
        if self.source_pitch is not None and (type(self.source_pitch) is not int or not 0 <= self.source_pitch <= 127):
            raise ValueError("Invalid source drum MIDI note")


DEFAULT_LANES = (
    DrumLane("cymbal", "Cymbal", 49, 4, 49),
    DrumLane("hihat", "Hi-hat", 42, 3, 42),
    DrumLane("tom", "Tom", 47, 2, 47),
    DrumLane("snare", "Snare", 38, 1, 38),
    DrumLane("kick", "Kick", 36, 0, 36),
)


def validate_lanes(lanes: list[DrumLane]) -> None:
    if not lanes or len(lanes) > 128:
        raise ValueError("Choose between 1 and 128 drum lanes")
    for attribute in ("id", "pitch", "source_pitch"):
        values = [getattr(lane, attribute) for lane in lanes if getattr(lane, attribute) is not None]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate drum lane {attribute}; choose a different assignment")


def read_lanes(value) -> list[DrumLane]:
    if type(value) is not list:
        raise ValueError("Drum lanes must be a list")
    lanes = []
    for item in value:
        if type(item) is not dict or set(item) != {"id", "name", "pitch", "family", "source_pitch"}:
            raise ValueError("Invalid drum lane settings")
        lanes.append(DrumLane(**item))
    validate_lanes(lanes)
    return lanes


def drum_name(pitch: int) -> str:
    from .musicxml import drum_piece

    percussion = {
        58: "Vibraslap", 60: "High Bongo", 61: "Low Bongo", 62: "Mute High Conga",
        63: "Open High Conga", 64: "Low Conga", 65: "High Timbale", 66: "Low Timbale",
        67: "High Agogo", 68: "Low Agogo", 69: "Cabasa", 70: "Maracas",
        71: "Short Whistle", 72: "Long Whistle", 73: "Short Guiro", 74: "Long Guiro",
        75: "Claves", 76: "High Wood Block", 77: "Low Wood Block",
        78: "Mute Cuica", 79: "Open Cuica", 80: "Mute Triangle", 81: "Open Triangle",
    }
    return percussion.get(pitch, drum_piece(pitch).name)


def lanes_for(track: "Track", extra_pitches=()) -> list[DrumLane]:
    lanes = (read_lanes(track.settings["drum_lanes"]) if "drum_lanes" in track.settings
             else list(DEFAULT_LANES))
    pitches = {note.pitch for note in track.notes.generated + track.notes.authored}
    pitches.update(pitch for _, _, pitch in track.notes.rejections if pitch is not None)
    pitches.update(int(row["pitch"]) for row in track.training if row.get("domain") == "drum")
    pitches.update(extra_pitches)
    outputs = {lane.pitch for lane in lanes}
    sources = {lane.source_pitch for lane in lanes}
    ids = {lane.id for lane in lanes}
    for pitch in sorted(pitches - outputs):
        identity = f"gm-{pitch}"
        while identity in ids:
            identity += "-extra"
        lane = DrumLane(identity, drum_name(pitch), pitch, drum_class(pitch),
                        None if pitch in sources else pitch)
        lanes.append(lane)
        ids.add(identity)
        sources.add(lane.source_pitch)
    return lanes


def family_for(track: "Track", pitch: int) -> int | None:
    return next(lane.family for lane in lanes_for(track, (pitch,)) if lane.pitch == pitch)


def output_pitch(lanes: list[DrumLane], source_pitch: int) -> int:
    return next((lane.pitch for lane in lanes if lane.source_pitch == source_pitch), source_pitch)


def remap_generated(track: "Track", before: list[DrumLane], after: list[DrumLane]) -> None:
    targets = {lane.id: lane.pitch for lane in after}
    mapping = {lane.pitch: targets[lane.id] for lane in before if lane.id in targets}
    track.notes.generated = [replace(note, pitch=mapping.get(note.pitch, note.pitch))
                             for note in track.notes.generated]


def set_lanes(track: "Track", lanes: list[DrumLane]) -> None:
    if track.role != "drums":
        raise ValueError("Drum lanes belong on a drums track")
    validate_lanes(lanes)
    before = lanes_for(track)
    targets = {lane.id: lane for lane in lanes}
    if any(lane.id not in targets for lane in before):
        raise ValueError("Existing drum lanes cannot be removed")
    for lane in before:
        target = targets[lane.id]
        if (lane.family, lane.source_pitch) != (target.family, target.source_pitch):
            raise ValueError("Changing an output must preserve its acoustic identity")
    mapping = {lane.pitch: targets[lane.id].pitch for lane in before}
    families = {lane.pitch: lane.family for lane in before}
    remap_generated(track, before, lanes)
    track.notes.authored = [replace(note, pitch=mapping.get(note.pitch, note.pitch))
                            for note in track.notes.authored]
    track.notes.rejections = [(a, b, mapping.get(pitch, pitch)) for a, b, pitch in track.notes.rejections]
    track.training = [
        {**row, "pitch": mapping.get(row["pitch"], row["pitch"]),
         "family": row.get("family", families[row["pitch"]])}
        if row.get("domain") == "drum" else row for row in track.training
    ]
    track.settings["drum_lanes"] = [asdict(lane) for lane in lanes]
    track.notes.revision += 1
