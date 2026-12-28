"""What Souffly expects from a presentation program. Implemented by freeshow.py and songbeamer.py."""
from __future__ import annotations

from dataclasses import dataclass

from .song import Position


class PresenterError(RuntimeError):
    pass


@dataclass(frozen=True)
class Output:
    show_id: str
    layout: str | None
    pos: Position
    revision: str = ""  # whenever this changes, the song is read again


def connect(cfg):
    """The program chosen in the settings."""
    if cfg.program == "songbeamer":
        from .songbeamer import SongBeamer

        return SongBeamer(cfg.songbeamer_host, cfg.songbeamer_port, cfg.songbeamer_folder, cfg.songbeamer_language)
    from .freeshow import FreeShow

    return FreeShow(cfg.freeshow_host, cfg.freeshow_port, cfg.freeshow_password)
