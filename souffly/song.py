"""The song as a flat list of click steps, and how a FreeShow show is turned into one.

A "step" is exactly what is visible after one click on "next": a slide, or one subline of it.
For FreeShow, the order mirrors its own logic
(src/frontend/components/helpers/OutputHelper.ts, getNextSlide).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Position:
    """Output position as reported by get_output in FreeShow. SongBeamer only uses index (the page)."""

    index: int
    line: int = 0
    reveal: int = 0
    clicked: bool = False


@dataclass
class Step:
    pos: Position
    text: str
    group: str = ""
    passthrough: bool = False  # click in between without text of its own (e.g. line reveal at 0)
    loops: bool = False  # FreeShow goes back to the start after this slide

    @property
    def blank(self) -> bool:
        return not self.text


@dataclass
class Song:
    id: str
    layout: str
    name: str
    steps: list[Step] = field(default_factory=list)
    max_lines: int = 0  # lines of the longest slide

    def find(self, pos: Position) -> int | None:
        """Step for a position. For an unknown line, the last step before it."""
        best = None
        for i, s in enumerate(self.steps):
            if s.pos == pos:
                return i
            p = s.pos
            if p.index == pos.index and (p.line, p.reveal, p.clicked) <= (pos.line, pos.reveal, pos.clicked):
                best = i
            elif p.index == pos.index and best is None:
                best = i
        return best

    def next_text(self, i: int) -> int | None:
        for k in range(i + 1, len(self.steps)):
            if not self.steps[k].blank:
                return k
        return None


def _line_text(line: dict) -> str:
    text = "".join(str(t.get("value") or "") for t in line.get("text") or [])
    text = re.sub(r"\{[^}]*\}", "", text)  # dynamic values
    text = re.sub(r"<br\s*/?>|\x0b|\u2028", " ", text)
    return " ".join(text.split())


def item_lines(item: dict) -> list[str]:
    """Only the lines that FreeShow counts as well (getItemWithMostLines)."""
    out = []
    for line in item.get("lines") or []:
        parts = line.get("text")
        if isinstance(parts, list) and any(t.get("value") is not None for t in parts):
            out.append(_line_text(line))
    return out


def _flatten(children) -> list[str]:
    out = []
    for c in children or []:
        out.extend(c) if isinstance(c, list) else out.append(c)
    return out


def layout_slides(show: dict, layout_id: str) -> list[tuple[dict, dict, str]]:
    """(slide, layout data, group name) in the order of FreeShow's layoutRef."""
    slides = show.get("slides") or {}
    out = []
    for entry in ((show.get("layouts") or {}).get(layout_id) or {}).get("slides") or []:
        parent = slides.get((entry or {}).get("id"))
        if not parent:
            continue
        group = parent.get("group") or ""
        out.append((parent, entry, group))
        for cid in _flatten(parent.get("children")):
            if cid in slides:
                out.append((slides[cid], (entry.get("children") or {}).get(cid) or {}, group))
    return out


def build_song(show_id: str, show: dict, layout_id: str | None, lines_per_step: int) -> Song:
    """lines_per_step is "Max lines per textbox" in the FreeShow output style. 0 means the whole slide."""
    layout_id = layout_id or (show.get("settings") or {}).get("activeLayout") or ""
    song = Song(show_id, layout_id, show.get("name") or show_id)
    n = max(0, int(lines_per_step))

    for index, (slide, data, group) in enumerate(layout_slides(show, layout_id)):
        items = slide.get("items") or []
        all_lines = [item_lines(i) for i in items]
        main = max(all_lines, key=len, default=[])  # text box with the most lines
        song.max_lines = max(song.max_lines, len(main))
        if data.get("disabled"):
            continue

        reveal_lines = max((ls for i, ls in zip(items, all_lines) if i.get("lineReveal")), key=len, default=[])
        has_reveal = any(i.get("lineReveal") for i in items)
        has_click = any(i.get("clickReveal") for i in items)

        pos = Position(index)
        while True:
            if has_reveal:
                text = reveal_lines[pos.reveal - 1] if 0 < pos.reveal <= len(reveal_lines) else ""
                passthrough = pos.reveal == 0 and bool(reveal_lines)
            elif n:
                text = " ".join(main[pos.line : pos.line + n])
                passthrough = pos.line >= len(main) > 0
            else:
                text = "" if pos.clicked else " ".join(main)
                passthrough = pos.clicked
            song.steps.append(Step(pos, text.strip(), group, passthrough, bool(data.get("end"))))

            lines_done = not n or pos.line + n >= len(main)
            click_done = not has_click or pos.clicked
            reveal_done = not has_reveal or pos.reveal >= len(reveal_lines)
            if lines_done and click_done and reveal_done:
                break
            pos = Position(
                index,
                pos.line + n if n else 0,
                pos.reveal + 1 if has_reveal and click_done else 0,
                has_click,
            )
    return song


def song_from_text(text: str, lines_per_step: int = 1, name: str = "Text") -> Song:
    """Builds a song from plain text: empty line = new slide, "[Chorus]" = group name."""
    slides, order, group = {}, [], ""
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if lines and re.fullmatch(r"\[.*\]", lines[0]):
            group = lines.pop(0)[1:-1]
        if not lines:
            continue
        sid = f"s{len(slides)}"
        slides[sid] = {"group": group, "items": [{"lines": [{"text": [{"value": l}]} for l in lines]}]}
        order.append({"id": sid})
    show = {"name": name, "slides": slides, "layouts": {"l": {"slides": order}}, "settings": {"activeLayout": "l"}}
    return build_song("text", show, "l", lines_per_step)
