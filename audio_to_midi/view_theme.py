"""Shared display-only colors for the CQT and standard notation."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ViewTheme:
    name: str
    background: str
    ink: str
    muted: str
    staff_line: str
    grid: str
    beat_grid: str
    bar_line: str
    cursor: str
    selection: str
    envelope: str
    overview: str
    authored: str
    generated: str
    note_edge: str
    selected_edge: str
    lyric: str
    accent: str
    row_overlay: tuple[int, int, int, int]
    pitch_line: tuple[int, int, int, int]
    cqt_colors: tuple[str, ...]
    label: str
    is_light: bool = False
    cqt_interpolation: str = "rgb"


THEMES = {
    "dark": ViewTheme(
        "dark", "#171d28", "#e2e8f0", "#8994a7", "#b5bfce", "#4c607a", "#b09a82",
        "#ffffff", "#4ade80", "#4fc3d9", "#42657c", "#101620", "#84dba7", "#6b9fe8",
        "#0d1118", "#ffffff", "#101820", "#f7b554", (0, 0, 0, 45), (150, 165, 195, 60),
        ("#0c101a", "#281e5a", "#962d6e", "#f07832", "#fcf0a0"), "Classic",
    ),
    "light": ViewTheme(
        "light", "#ffffff", "#1d2733", "#5d6877", "#7b8794", "#b7c2ce", "#8c7561",
        "#334155", "#137a3b", "#007f99", "#547487", "#f3efe5", "#217a46", "#2663aa",
        "#f4f6f8", "#15253b", "#ffffff", "#97610c", (80, 93, 109, 20), (70, 86, 110, 70),
        ("#f3efe5", "#d3e17c", "#23b823", "#0065c3", "#000000"), "Saved gradient", True,
    ),
}

for name, label, light_colors, dark_colors in (
    ("blue", "Yellow to blue",
     ("#f8f8f6", "#80ce84", "#1da7a0", "#073062", "#000024"),
     ("#090907", "#2d7530", "#41ded6", "#7db3f6", "#b2b2ff")),
    ("mint", "Green to magenta",
     ("#f6f8f6", "#80cace", "#1d24a7", "#390762", "#240024"),
     ("#070907", "#2d7175", "#4149de", "#bf7df6", "#ffb2ff")),
    ("amber", "Blue to amber",
     ("#f6f7f8", "#80cea3", "#5ba71d", "#625d07", "#241200"),
     ("#070809", "#2d754d", "#88de41", "#f6f07d", "#ffd9b2")),
):
    for appearance, colors in (("light", light_colors), ("dark", dark_colors)):
        key = f"{appearance}-{name}"
        THEMES[key] = replace(
            THEMES[appearance], name=key, label=label, cqt_colors=colors, cqt_interpolation="hsl",
        )


def view_theme(name: str) -> ViewTheme:
    if name not in THEMES:
        raise ValueError(f"Unknown display theme: {name!r}.")
    return THEMES[name]
