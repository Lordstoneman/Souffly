"""Settings (config.json) and learned song arrangements (history.json)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ("freeshow", "songbeamer")


@dataclass
class Config:
    program: str = "freeshow"  # "freeshow" or "songbeamer"

    freeshow_host: str = "127.0.0.1"
    freeshow_port: int = 5506
    freeshow_password: str = ""

    songbeamer_host: str = "127.0.0.1"
    songbeamer_port: int = 10023
    songbeamer_folder: str = ""  # only if SongBeamer runs on another computer: where its songs can be read from here
    songbeamer_language: int = 0  # language that is sung (1 to 4), 0 = the first one shown

    audio_device: str | int | None = None  # number or part of the name, None = default
    audio_channel: str = "1"  # channel of the interface, several with plus: "1+3". Vocals only works best.

    lines_per_step: int | None = None  # "Max lines per textbox" in the FreeShow output style, None = not measured yet
    lead_seconds: float = 0.0  # switch earlier (positive) or later (negative) than normal
    threads: int = 0  # CPU cores for the recognition, 0 = automatic

    web_port: int = 8765

    @classmethod
    def load(cls, path: Path) -> "Config":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise SystemExit(f"{path} is not valid JSON: {e}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        cfg.audio_channel = str(cfg.audio_channel)
        cfg.program = str(cfg.program).lower()
        if cfg.program not in PROGRAMS:
            raise SystemExit(f'{path}: program must be "freeshow" or "songbeamer".')
        if unknown:
            print(f"Removed settings that are no longer used from {path.name}: {', '.join(unknown)}")
            cfg.save(path)
        return cfg

    def save(self, path: Path) -> None:
        _write_json(path, asdict(self))


class History:
    """Remembers for each song which step followed which. This is the basis for guessing what comes next."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self._data: dict = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._data = {}

    @staticmethod
    def _key(song) -> str:
        # Includes the number of steps: once a song is rearranged, old transitions no longer apply
        return f"{song.id}/{song.layout}/{len(song.steps)}"

    def transitions(self, song) -> dict[tuple[int, int], int]:
        raw = self._data.get(self._key(song), {})
        return {tuple(map(int, k.split(">"))): n for k, n in raw.items()}

    def add(self, song, a: int, b: int) -> None:
        """Stores only transitions that differ from the arrangement, and the regular ones competing with them."""
        songs = self._data.setdefault(self._key(song), {})
        natural = b == song.next_text(a)
        if natural and not any(k.startswith(f"{a}>") for k in songs):
            return
        songs[f"{a}>{b}"] = min(songs.get(f"{a}>{b}", 0) + 1, 20)
        _write_json(self.path, self._data)

    def forget(self, song) -> None:
        if self._data.pop(self._key(song), None) is not None:
            _write_json(self.path, self._data)


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
